"""Smooth live video for the camera demo, served as MJPEG at http://localhost:<port>/.

The ESP32 needs ~0.6 s per frame, so anything that only updates after inference looks frozen.
Here the camera's reader thread pushes every frame (~30 fps), with the newest decision drawn
on top, independent of the board. Open the page in a browser next to the dashboard.
"""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

PAGE = b"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>FarmGuard live</title>
<style>body{margin:0;background:#111}img{width:100%;height:100vh;object-fit:contain}</style>
</head><body><img src="/stream" alt="live camera"></body></html>"""

# BGR. Elephant and deer both light up blue, like the ESP32's blue LED; the text says which.
ALERT_COLORS = {3: (255, 60, 0), 2: (255, 60, 0)}
FLASH_HZ = 2.5  # the border blinks like the LED; the banner stays readable


class LiveView:
    """Keeps the newest annotated JPEG and serves it to any number of browser tabs."""

    def __init__(
        self, port: int = 8766, fps: float = 30.0, alert_hold_s: float = 6.0, roi: float = 1.0
    ) -> None:
        import cv2

        self.cv2 = cv2
        # A little under one frame period: with exactly 1/fps, a frame arriving a millisecond
        # early is dropped and the video falls to a half or a third of the camera's rate.
        self.min_dt = 0.7 / fps
        self.alert_hold_s = alert_hold_s
        self.roi = roi  # guide box = what the model sees
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq = 0
        self._last_push = 0.0
        self.status = "waiting for motion"
        self._alert: tuple[str, int, float] | None = None  # text, level, until
        view = self

        class Handler(BaseHTTPRequestHandler):
            disable_nagle_algorithm = True  # send every frame at once

            def log_message(self, *_: object) -> None:  # keep the console clean
                pass

            def do_GET(self) -> None:  # noqa: N802 - http.server API name
                if self.path != "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(PAGE)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                seen = 0
                try:
                    while True:
                        with view._cond:
                            view._cond.wait_for(lambda s=seen: view._seq > s, timeout=5.0)
                            jpeg, seen = view._jpeg, view._seq
                        if jpeg is None:
                            continue
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpeg)).encode()
                            + b"\r\n\r\n"
                            + jpeg
                            + b"\r\n"
                        )
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        self.url = f"http://localhost:{port}/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def set_status(self, text: str) -> None:
        self.status = text

    def set_alert(self, text: str, level: int) -> None:
        self._alert = (text, level, time.monotonic() + self.alert_hold_s)

    def push(self, frame_bgr: np.ndarray) -> None:
        """Annotate and publish a camera frame (rate-limited to ``fps``)."""
        now = time.monotonic()
        if now - self._last_push < self.min_dt:
            return
        self._last_push = now
        cv2 = self.cv2
        img = frame_bgr.copy()
        h, w = img.shape[:2]
        if self.roi < 1.0:
            bw, bh = round(w * self.roi), round(h * self.roi)
            x0, y0 = (w - bw) // 2, (h - bh) // 2
            cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (0, 255, 0), 2)
            cv2.putText(
                img,
                "model sees this box",
                (x0 + 6, y0 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
        cv2.rectangle(img, (0, h - 34), (w, h), (0, 0, 0), -1)
        cv2.putText(img, self.status, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255))
        if self._alert and now < self._alert[2]:
            text, level, _ = self._alert
            color = ALERT_COLORS.get(level, (255, 255, 255))
            if int(now * FLASH_HZ * 2) % 2 == 0:
                cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, 24)
            cv2.rectangle(img, (0, 0), (w, 44), color, -1)
            cv2.putText(img, text, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            return
        with self._cond:
            self._jpeg = buf.tobytes()
            self._seq += 1
            self._cond.notify_all()

    def close(self) -> None:
        self.server.shutdown()
