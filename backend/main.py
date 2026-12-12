import asyncio
import hmac
import json
import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import List, Optional

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, field_validator

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
log = logging.getLogger("zone-guard")


BASE = Path(__file__).parent
load_dotenv(BASE / ".env")
CONFIG_PATH = Path(os.getenv("CONFIG_PATH", BASE / "cameras.json"))
DATA_DIR = Path(os.getenv("DATA_DIR", BASE / "data"))
ZONES_PATH = DATA_DIR / "zones.json"
TOKENS_PATH = DATA_DIR / "tokens.json"

API_KEY = os.getenv(
    "API_KEY", ""
)  # optional shared secret; the app sends it in x-api-key
MODEL_PATH = os.getenv("YOLO_MODEL", "yolov8n.pt")
CONF = float(os.getenv("DETECT_CONF", "0.5"))  # min confidence for a person
IMGSZ = int(os.getenv("DETECT_IMGSZ", "640"))
DEVICE = os.getenv("DETECT_DEVICE", "cpu")  # "cpu", "0" (CUDA GPU), "mps" (Apple)
DETECT_FPS = float(
    os.getenv("DETECT_FPS", "2")
)  # detection passes per second (all cameras together cycle)
CONFIRM_FRAMES = int(
    os.getenv("CONFIRM_FRAMES", "2")
)  # consecutive hits before alerting (filters flicker)
CLEAR_SECONDS = float(
    os.getenv("CLEAR_SECONDS", "8")
)  # empty this long -> zone considered clear again
REPEAT_SECONDS = float(
    os.getenv("REPEAT_SECONDS", "120")
)  # re-alert while someone stays inside (0 = never)
ZONE_POINT = os.getenv(
    "ZONE_POINT", "foot"
)  # "foot" = bottom-centre of the person box, "center" = box centre
EXPO_PUSH_URL = "https://exp.host/--/api/v2/push/send"
EXPO_ACCESS_TOKEN = os.getenv(
    "EXPO_ACCESS_TOKEN", ""
)  # only if you enabled push security in your Expo account

DEFAULT_ZONE = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]


# --------------------------------------------------------------------------- geometry
def order_polygon(points) -> List[List[float]]:
    """Sort points clockwise around their centroid so any 4 taps make a simple polygon."""
    pts = np.array(points, dtype=np.float64)
    c = pts.mean(axis=0)
    order = np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
    return pts[order].tolist()


def polygon_area(points) -> float:
    pts = np.array(points, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def point_in_polygon(pt, polygon) -> bool:
    contour = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(contour, (float(pt[0]), float(pt[1])), False) >= 0


# --------------------------------------------------------------------------- persistence
class JsonFile:
    def __init__(self, path: Path, default):
        self.path = path
        self.default = default
        self.lock = threading.Lock()

    def read(self):
        with self.lock:
            try:
                return json.loads(self.path.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                return json.loads(json.dumps(self.default))

    def write(self, data):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2))
            tmp.replace(self.path)


zones_file = JsonFile(ZONES_PATH, {})
tokens_file = JsonFile(TOKENS_PATH, [])


# --------------------------------------------------------------------------- notifications
class Notifier:
    def __init__(self):
        self.tokens = set(tokens_file.read())
        self.events = deque(maxlen=100)
        self.next_id = 1
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=2)

    def add_token(self, token: str):
        if not (
            token.startswith("ExponentPushToken[") or token.startswith("ExpoPushToken[")
        ):
            raise ValueError("not an Expo push token")
        with self.lock:
            self.tokens.add(token)
            tokens_file.write(sorted(self.tokens))

    def remove_token(self, token: str):
        with self.lock:
            self.tokens.discard(token)
            tokens_file.write(sorted(self.tokens))

    def add_event(self, camera_id: str, camera_name: str, message: str) -> dict:
        with self.lock:
            event = {
                "id": self.next_id,
                "camera_id": camera_id,
                "camera_name": camera_name,
                "message": message,
                "time": datetime.now().isoformat(timespec="seconds"),
            }
            self.next_id += 1
            self.events.append(event)
        return event

    def push(self, title: str, body: str, data: Optional[dict] = None):
        with self.lock:
            tokens = list(self.tokens)
        if not tokens:
            log.info("No registered phones; skipping push")
            return
        messages = [
            {
                "to": t,
                "title": title,
                "body": body,
                "sound": "default",
                "priority": "high",
                "channelId": "alerts",
                "data": data or {},
            }
            for t in tokens
        ]
        self.pool.submit(self._send, messages)

    def _send(self, messages):
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if EXPO_ACCESS_TOKEN:
            headers["Authorization"] = f"Bearer {EXPO_ACCESS_TOKEN}"
        try:
            r = requests.post(EXPO_PUSH_URL, json=messages, headers=headers, timeout=10)
            tickets = r.json().get("data", [])
            for msg, ticket in zip(messages, tickets):
                if ticket.get("status") == "error":
                    err = (ticket.get("details") or {}).get("error")
                    log.warning(
                        "Push error for %s: %s", msg["to"], ticket.get("message")
                    )
                    if err == "DeviceNotRegistered":
                        self.remove_token(msg["to"])
        except Exception as exc:  # network down etc. must never kill detection
            log.warning("Push request failed: %s", exc)


notifier = Notifier()


# --------------------------------------------------------------------------- detector
class PersonDetector:
    def __init__(self):
        self.model = None

    def load(self):
        from ultralytics import (
            YOLO,
        )  # imported lazily: heavy, and downloads weights on first run

        log.info("Loading %s on %s ...", MODEL_PATH, DEVICE)
        self.model = YOLO(MODEL_PATH)

    def detect(self, frame):
        """Return [(x1, y1, x2, y2, conf)] for every person, normalized to 0..1."""
        h, w = frame.shape[:2]
        result = self.model.predict(
            frame, classes=[0], conf=CONF, imgsz=IMGSZ, device=DEVICE, verbose=False
        )[0]
        people = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            people.append((x1 / w, y1 / h, x2 / w, y2 / h, float(box.conf[0])))
        return people


detector = PersonDetector()


# --------------------------------------------------------------------------- camera worker
class CameraWorker:
    def __init__(self, cfg: dict, zone):
        self.id = cfg["id"]
        self.name = cfg.get("name", self.id)
        self.rtsp = cfg["rtsp"]
        self._zone = order_polygon(zone)
        self._zone_lock = threading.Lock()

        self._frame = None
        self._frame_id = 0
        self._frame_lock = threading.Lock()
        self.size = (0, 0)
        self.last_frame_time = 0.0

        self.boxes = []
        self.people_count = 0
        self.person_in_zone = False
        self._hits = 0
        self._last_inside = 0.0
        self._last_alert = 0.0

        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._grab_loop, name=f"grab-{self.id}", daemon=True
        )

    # -- lifecycle
    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()

    # -- zone
    def get_zone(self):
        with self._zone_lock:
            return [list(p) for p in self._zone]

    def set_zone(self, points):
        ordered = order_polygon(points)
        with self._zone_lock:
            self._zone = ordered
        # a new zone starts fresh so we don't carry over stale "inside" state
        self._hits = 0
        self.person_in_zone = False
        return ordered

    # -- frames
    @property
    def online(self) -> bool:
        return (time.time() - self.last_frame_time) < 6.0

    def get_frame(self):
        with self._frame_lock:
            return self._frame, self._frame_id

    def _open(self):
        try:
            return cv2.VideoCapture(
                self.rtsp,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    8000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    8000,
                ],
            )
        except TypeError:  # older OpenCV without the params argument
            return cv2.VideoCapture(self.rtsp, cv2.CAP_FFMPEG)

    def _grab_loop(self):
        backoff = 1.0
        while not self._stop.is_set():
            cap = self._open()
            if not cap.isOpened():
                log.warning("[%s] cannot open stream, retry in %.0fs", self.id, backoff)
                cap.release()
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 30.0)
                continue
            log.info("[%s] stream connected", self.id)
            backoff = 1.0
            fails = 0
            while not self._stop.is_set():
                ok, frame = (
                    cap.read()
                )  # reading nonstop keeps us on the newest frame (no lag buildup)
                if not ok:
                    fails += 1
                    if fails > 20:
                        break
                    time.sleep(0.05)
                    continue
                fails = 0
                with self._frame_lock:
                    self._frame = frame
                    self._frame_id += 1
                self.size = (frame.shape[1], frame.shape[0])
                self.last_frame_time = time.time()
            cap.release()
            log.warning("[%s] stream lost, reconnecting", self.id)

    # -- detection state machine
    def update_detection(self, people, now: float) -> Optional[dict]:
        """Feed detections (normalized boxes). Returns an event dict when an alert should fire."""
        zone = self.get_zone()
        boxes, inside_any = [], False
        for x1, y1, x2, y2, conf in people:
            px = (x1 + x2) / 2
            py = y2 if ZONE_POINT == "foot" else (y1 + y2) / 2
            inside = point_in_polygon((px, py), zone)
            inside_any = inside_any or inside
            boxes.append(
                {"box": [x1, y1, x2, y2], "conf": round(conf, 2), "inside": inside}
            )
        self.boxes = boxes
        self.people_count = len(boxes)

        fire = False
        if inside_any:
            self._hits += 1
            self._last_inside = now
            if self._hits >= CONFIRM_FRAMES:
                if not self.person_in_zone:
                    self.person_in_zone = True
                    fire = True
                elif REPEAT_SECONDS > 0 and now - self._last_alert >= REPEAT_SECONDS:
                    fire = True
        else:
            self._hits = 0
            if self.person_in_zone and now - self._last_inside >= CLEAR_SECONDS:
                self.person_in_zone = False

        if fire:
            self._last_alert = now
            return notifier.add_event(
                self.id, self.name, f"Person detected inside the zone on {self.name}"
            )
        return None

    def status(self) -> dict:
        w, h = self.size
        return {
            "id": self.id,
            "name": self.name,
            "online": self.online,
            "aspect": round(w / h, 4) if h else 16 / 9,
            "zone": self.get_zone(),
            "person_in_zone": self.person_in_zone,
            "people_count": self.people_count,
            "boxes": self.boxes if self.online else [],
        }


# --------------------------------------------------------------------------- startup wiring
def load_workers() -> dict:
    if not CONFIG_PATH.exists():
        raise SystemExit(
            f"Missing {CONFIG_PATH}. Copy cameras.example.json to cameras.json and edit the RTSP URLs."
        )
    cfg = json.loads(CONFIG_PATH.read_text())
    saved = zones_file.read()
    workers = {}
    for cam in cfg["cameras"]:
        zone = saved.get(cam["id"]) or cam.get("zone") or DEFAULT_ZONE
        workers[cam["id"]] = CameraWorker(cam, zone)
    return workers


workers = load_workers()
stop_event = threading.Event()


def detection_loop():
    try:
        detector.load()
    except Exception:
        log.exception("Could not load the YOLO model - detection is disabled")
        return
    last_seen = {}
    period = 1.0 / max(DETECT_FPS, 0.1)
    while not stop_event.is_set():
        started = time.time()
        for w in workers.values():
            if not w.online:
                w.boxes, w.people_count, w.person_in_zone = [], 0, False
                continue
            frame, fid = w.get_frame()
            if frame is None or fid == last_seen.get(w.id):
                continue
            last_seen[w.id] = fid
            try:
                people = detector.detect(frame)
                event = w.update_detection(people, time.time())
            except Exception:
                log.exception("[%s] detection failed", w.id)
                continue
            if event:
                log.info("ALERT %s", event["message"])
                notifier.push(
                    "Person in zone",
                    event["message"],
                    {"camera_id": w.id, "event_id": event["id"]},
                )
        stop_event.wait(max(0.0, period - (time.time() - started)))


@asynccontextmanager
async def lifespan(_: FastAPI):
    for w in workers.values():
        w.start()
    threading.Thread(target=detection_loop, name="detector", daemon=True).start()
    yield
    stop_event.set()
    for w in workers.values():
        w.stop()


# --------------------------------------------------------------------------- API
def require_key(
    x_api_key: Optional[str] = Header(None), key: Optional[str] = Query(None)
):
    if API_KEY and not hmac.compare_digest((x_api_key or key or ""), API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key")


app = FastAPI(title="Zone Guard", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)
api = APIRouter(dependencies=[Depends(require_key)])


class ZoneIn(BaseModel):
    points: List[List[float]]

    @field_validator("points")
    @classmethod
    def validate_points(cls, v):
        if len(v) != 4:
            raise ValueError("exactly 4 points are required")
        for p in v:
            if len(p) != 2 or not all(0.0 <= c <= 1.0 for c in p):
                raise ValueError(
                    "each point must be [x, y] with values between 0 and 1"
                )
        if polygon_area(order_polygon(v)) < 0.005:
            raise ValueError("zone is too small or the points are in a line")
        return v


class DeviceIn(BaseModel):
    token: str


def get_worker(camera_id: str) -> CameraWorker:
    w = workers.get(camera_id)
    if not w:
        raise HTTPException(status_code=404, detail="Unknown camera")
    return w


@app.get("/health")
def health():
    return {
        "ok": True,
        "cameras": len(workers),
        "model_loaded": detector.model is not None,
    }


@api.get("/cameras")
def list_cameras():
    return [w.status() for w in workers.values()]


@api.get("/cameras/{camera_id}/snapshot")
def snapshot(
    camera_id: str,
    w: int = Query(640, ge=160, le=1920),
    q: int = Query(70, ge=30, le=95),
):
    cam = get_worker(camera_id)
    frame, _ = cam.get_frame()
    if frame is None or not cam.online:
        raise HTTPException(status_code=503, detail="No video from this camera")
    if w < frame.shape[1]:
        h = int(frame.shape[0] * w / frame.shape[1])
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise HTTPException(status_code=500, detail="Encode failed")
    return Response(
        buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"}
    )


@api.get("/cameras/{camera_id}/stream")
async def stream(
    camera_id: str,
    w: int = Query(640, ge=160, le=1920),
    fps: int = Query(10, ge=1, le=30),
    q: int = Query(60, ge=30, le=95),
):
    """One long-lived MJPEG connection: the server pushes every new frame, no per-frame requests."""
    cam = get_worker(camera_id)

    async def frames():
        last_id = -1
        interval = 1.0 / fps
        while True:
            started = time.time()
            frame, fid = cam.get_frame()
            if frame is not None and fid != last_id and cam.online:
                last_id = fid
                if w < frame.shape[1]:
                    frame = cv2.resize(
                        frame,
                        (w, int(frame.shape[0] * w / frame.shape[1])),
                        interpolation=cv2.INTER_AREA,
                    )
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, q])
                if ok:
                    data = buf.tobytes()
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(data)).encode()
                        + b"\r\n\r\n"
                        + data
                        + b"\r\n"
                    )
            await asyncio.sleep(max(0.005, interval - (time.time() - started)))

    return StreamingResponse(
        frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@api.get("/cameras/{camera_id}/zone")
def get_zone(camera_id: str):
    return {"points": get_worker(camera_id).get_zone()}


@api.put("/cameras/{camera_id}/zone")
def put_zone(camera_id: str, body: ZoneIn):
    cam = get_worker(camera_id)
    ordered = cam.set_zone(body.points)
    saved = zones_file.read()
    saved[camera_id] = ordered
    zones_file.write(saved)
    log.info("[%s] zone updated", camera_id)
    return {"points": ordered}


@api.post("/devices")
def register_device(body: DeviceIn):
    try:
        notifier.add_token(body.token)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True}


@api.get("/events")
def events(after: int = 0):
    return [e for e in list(notifier.events) if e["id"] > after]


@api.post("/test-notification")
def test_notification():
    notifier.push("Zone Guard test", "Push notifications are working.", {"test": True})
    return {"ok": True, "phones": len(notifier.tokens)}


app.include_router(api)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
