"""FactoryGuard 4.0 — Smart Factory Web Command Center (HTTP + MJPEG Server).

Zero external web dependencies (uses Python stdlib http.server + threading).
"""

from __future__ import annotations

import argparse
import base64
import json
import threading
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

from factory_engine import BASE_DIR, IMAGES_DIR, FactoryGuardEngine

TEMPLATE_PATH = BASE_DIR / "templates" / "dashboard.html"


class StreamManager:
    """Thread-safe background frame processor serving MJPEG & JSON telemetry."""

    def __init__(self, initial_source: str = "demo"):
        self.engine = FactoryGuardEngine()
        self.lock = threading.Lock()
        self.source_mode = initial_source  # "demo" | "webcam" | "upload"
        self.demo_paths = sorted(IMAGES_DIR.glob("*.png"))
        self.demo_idx = 0
        self.last_demo_step = 0.0
        self.uploaded_frame: np.ndarray | None = None
        self.uploaded_name = "Uploaded Frame"
        self.cap: cv2.VideoCapture | None = None
        self.latest_jpeg: bytes = b""
        self.latest_telemetry: dict = asdict(self.engine.telemetry)
        self.status_note = ""
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _release_cap(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def set_source(self, mode: str) -> dict:
        with self.lock:
            self._release_cap()
            self.status_note = ""
            if mode == "webcam":
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    cap.release()
                    self.source_mode = "demo"
                    self.status_note = "Webcam unavailable; reverted to Demo Sequence."
                else:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    self.cap = cap
                    self.source_mode = "webcam"
            elif mode == "upload" and self.uploaded_frame is not None:
                self.source_mode = "upload"
            else:
                self.source_mode = "demo"
            return {"source_mode": self.source_mode, "note": self.status_note}

    def set_uploaded_image(self, image_bytes: bytes, filename: str = "Uploaded Image") -> bool:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return False
        with self.lock:
            self._release_cap()
            self.uploaded_frame = img
            self.uploaded_name = filename
            self.source_mode = "upload"
            self.status_note = f"Inspecting {filename}"
        return True

    def update_config(self, payload: dict) -> dict:
        with self.lock:
            cfg = self.engine.config
            for field_name in (
                "enable_pose",
                "enable_cleanroom",
                "enable_smoking",
                "enable_object",
                "enable_hand_hmi",
                "draw_hand_mesh",
            ):
                if field_name in payload:
                    setattr(cfg, field_name, bool(payload[field_name]))
            if "manual_estop" in payload:
                self.engine.manual_estop = bool(payload["manual_estop"])
            return {
                "config": asdict(cfg),
                "manual_estop": self.engine.manual_estop,
            }

    def _next_raw_frame(self) -> tuple[np.ndarray | None, str]:
        if self.source_mode == "webcam" and self.cap is not None:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                return cv2.flip(frame, 1), "Live Webcam (0)"
            self._release_cap()
            self.source_mode = "demo"
            self.status_note = "Webcam stream ended; switched to Demo Sequence."

        if self.source_mode == "upload" and self.uploaded_frame is not None:
            return self.uploaded_frame.copy(), self.uploaded_name

        if self.demo_paths:
            now = time.time()
            if now - self.last_demo_step >= 1.6:
                self.demo_idx = (self.demo_idx + 1) % len(self.demo_paths)
                self.last_demo_step = now
            p = self.demo_paths[self.demo_idx]
            img = cv2.imread(str(p))
            return img, f"Demo: {p.name}"

        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(blank, "No Input Source Available", (140, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        return blank, "No Source"

    def _loop(self) -> None:
        while self.running:
            with self.lock:
                frame, src_name = self._next_raw_frame()
                if frame is not None:
                    annotated, snap = self.engine.process_frame(frame, source_name=src_name)
                    ok, enc = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if ok:
                        self.latest_jpeg = enc.tobytes()
                    payload = asdict(snap)
                    payload["source_mode"] = self.source_mode
                    payload["status_note"] = self.status_note
                    payload["manual_estop"] = self.engine.manual_estop
                    payload["config"] = asdict(self.engine.config)
                    self.latest_telemetry = payload
            time.sleep(0.12 if self.source_mode != "webcam" else 0.02)

    def get_snapshot(self) -> bytes:
        with self.lock:
            return self.latest_jpeg

    def get_telemetry(self) -> dict:
        with self.lock:
            return dict(self.latest_telemetry)

    def stop(self) -> None:
        self.running = False
        self._thread.join(timeout=2.0)
        with self.lock:
            self._release_cap()
            self.engine.close()


def make_handler(manager: StreamManager):
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, data: dict, status: int = 200) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                html = TEMPLATE_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if parsed.path == "/api/telemetry":
                self._send_json(manager.get_telemetry())
                return

            if parsed.path == "/api/snapshot.jpg":
                jpg = manager.get_snapshot()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
                return

            if parsed.path == "/api/report":
                tel = manager.get_telemetry()
                report = {
                    "project": "FactoryGuard 4.0 — Build 2036 Manufacturing Renaissance",
                    "team": "Crazy_Tech",
                    "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "summary": {
                        "oee_pct": tel.get("oee_pct"),
                        "safety_score": tel.get("safety_score"),
                        "batch_quality_pct": tel.get("batch_quality_pct"),
                        "supply_chain_gate": tel.get("supply_chain_gate"),
                        "cobot_state": tel.get("cobot_state"),
                    },
                    "counts": tel.get("counts"),
                    "models_loaded": tel.get("models_loaded"),
                    "recent_alerts": tel.get("recent_alerts"),
                }
                body = json.dumps(report, indent=2).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Disposition", 'attachment; filename="factoryguard_audit_report.json"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/video_feed":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    while manager.running:
                        jpg = manager.get_snapshot()
                        if jpg:
                            header = (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            )
                            self.wfile.write(header + jpg + b"\r\n")
                            self.wfile.flush()
                        time.sleep(0.08)
                except (BrokenPipeError, ConnectionResetError):
                    return

            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/api/config":
                    payload = self._read_json()
                    self._send_json(manager.update_config(payload))
                    return

                if parsed.path == "/api/source":
                    payload = self._read_json()
                    res = manager.set_source(str(payload.get("mode", "demo")))
                    self._send_json(res)
                    return

                if parsed.path == "/api/upload":
                    payload = self._read_json()
                    data_url = str(payload.get("image_base64", ""))
                    if "," in data_url:
                        data_url = data_url.split(",", 1)[1]
                    img_bytes = base64.b64decode(data_url)
                    ok = manager.set_uploaded_image(img_bytes, str(payload.get("filename", "Uploaded Image")))
                    if not ok:
                        self._send_json({"error": "Invalid image data"}, status=400)
                        return
                    self._send_json({"ok": True})
                    return

                if parsed.path == "/api/reset":
                    with manager.lock:
                        manager.engine.reset_session()
                    self._send_json({"ok": True})
                    return
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    return DashboardHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="FactoryGuard 4.0 Web Dashboard")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument("--source", default="demo", choices=["demo", "webcam"], help="Initial video source")
    args = parser.parse_args()

    manager = StreamManager(initial_source=args.source)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(manager))
    print(f"FactoryGuard 4.0 Command Center running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down FactoryGuard 4.0...")
    finally:
        server.server_close()
        manager.stop()


if __name__ == "__main__":
    main()
