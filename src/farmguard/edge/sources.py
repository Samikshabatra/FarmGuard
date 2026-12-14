"""Frame sources standing in for the camera-trap camera + PIR sensor.

* ``ReplaySource``: real LILA camera-trap sequences from the held-out split. Each sequence was
  already triggered by the trap's own PIR, so one sequence = one event.
* ``CameraSource``: laptop webcam (index) or phone camera (IP Webcam URL, e.g.
  ``http://192.168.1.5:8080/video``). A frame-difference motion gate plays the PIR: when motion
  starts, a burst of frames becomes one event.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


@dataclass
class Event:
    """One trigger: a short burst of frames (grayscale uint8, any size)."""

    event_id: str
    frames: list[np.ndarray]
    true_label: str | None = None
    is_night: bool | None = None
    meta: dict = field(default_factory=dict)


def center_crop(frame: np.ndarray, fraction: float) -> np.ndarray:
    """Centred crop keeping ``fraction`` of the width and height (1.0 = whole frame).

    A camera trap's animal fills much of the picture; a photo held up to a webcam does not.
    Cropping to a guide box gives the model a camera-trap-like field of view.
    """
    if fraction >= 1.0:
        return frame
    h, w = frame.shape[:2]
    ch, cw = max(1, round(h * fraction)), max(1, round(w * fraction))
    y, x = (h - ch) // 2, (w - cw) // 2
    return frame[y : y + ch, x : x + cw]


class ReplaySource:
    """Replay held-out camera-trap sequences as events."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        images_dir: Path,
        split: str = "test",
        night_only: bool = False,
        max_events: int = 0,
        max_frames: int = 3,
        seed: int = 0,
    ) -> None:
        df = manifest[manifest["split"] == split]
        if night_only:
            df = df[df["is_night"].astype(bool)]
        key = df["sequence_id"].fillna(df["image_key"]).astype(str)
        groups = list(df.assign(_seq=key).groupby("_seq", sort=False))
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(groups))
        self.groups = [groups[i] for i in order][: max_events or None]
        self.images_dir = images_dir
        self.max_frames = max_frames

    def __iter__(self) -> Iterator[Event]:
        for seq, g in self.groups:
            if "frame_num" in g:
                g = g.sort_values("frame_num", key=lambda s: pd.to_numeric(s, errors="coerce"))
            g = g.head(self.max_frames)
            frames = []
            for rel in g["local_path"]:
                with Image.open(self.images_dir / rel) as im:
                    frames.append(np.asarray(im.convert("L")))
            yield Event(
                str(seq),
                frames,
                str(g["fg_class"].iloc[0]),
                bool(g["is_night"].iloc[0]),
                {"group": str(g["group"].iloc[0])},
            )


class MotionGate:
    """Cheap PIR stand-in: mean absolute difference between consecutive small frames."""

    def __init__(self, threshold: float = 6.0, size: tuple[int, int] = (64, 48)) -> None:
        self.threshold = threshold
        self.size = size
        self.prev: np.ndarray | None = None

    def __call__(self, gray: np.ndarray) -> bool:
        small = np.asarray(Image.fromarray(gray).resize(self.size), dtype=np.float32)
        moved = self.prev is not None and float(np.abs(small - self.prev).mean()) > self.threshold
        self.prev = small
        return moved


class CameraSource:
    """Webcam / phone camera with a motion gate; yields one event per motion burst.

    A background thread keeps reading the stream and holds only the newest frame. Without it,
    OpenCV queues an IP Webcam MJPEG stream while the ESP32 works (~0.6 s per frame), so every
    later read would return a frame seconds old.
    """

    def __init__(
        self,
        device: int | str = 0,
        burst: int = 3,
        burst_interval_s: float = 0.4,
        rearm_s: float = 3.0,
        motion_threshold: float = 6.0,
        max_events: int = 0,
        read_timeout_s: float = 5.0,
        preview: Path | None = None,
        preview_every_s: float = 1.0,
        on_frame: Callable[[np.ndarray], None] | None = None,
        still_s: float = 0.5,
        settle_max_s: float = 2.5,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        import cv2

        self.cv2 = cv2
        self.cap = cv2.VideoCapture(device)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {device!r}")
        self.burst, self.interval, self.rearm = burst, burst_interval_s, rearm_s
        self.gate = MotionGate(motion_threshold)
        self.motion_threshold = motion_threshold
        # After a trigger, wait until the picture is still before the burst: otherwise the burst
        # catches the hand still moving the photo into place (blur, fingers, a face).
        self.still_s, self.settle_max_s = still_s, settle_max_s
        self.on_status = on_status
        self.max_events = max_events
        self.read_timeout_s = read_timeout_s
        self.preview, self.preview_every_s, self._last_preview = preview, preview_every_s, 0.0
        self.on_frame = on_frame  # every raw BGR frame, from the reader thread (live view)
        self.latest: np.ndarray | None = None
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 0  # frames received so far
        self._seen = 0  # last frame handed out
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            if self.on_frame is not None:
                try:
                    self.on_frame(frame)
                except Exception as e:  # never let the viewer kill the camera
                    print(f"[camera] live view error: {e}")
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def read_gray(self) -> np.ndarray:
        """Newest frame not handed out yet, as grayscale uint8 (waits for one if needed)."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > self._seen, self.read_timeout_s):
                raise RuntimeError(f"no camera frame for {self.read_timeout_s:.0f} s")
            frame, self._seen = self._frame, self._seq
        gray = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2GRAY)
        self.latest = gray
        return gray

    def capture_burst(self) -> list[np.ndarray]:
        """Grab ``burst`` frames spaced ``burst_interval_s`` apart."""
        frames = []
        for i in range(self.burst):
            if i:  # no pause after the last frame: the board can start on it at once
                time.sleep(self.interval)
            frames.append(self.read_gray())
        return frames

    def _save_preview(self, gray: np.ndarray) -> None:
        """Idle frames for the dashboard, at most once per ``preview_every_s``."""
        now = time.monotonic()
        if self.preview is None or now - self._last_preview < self.preview_every_s:
            return
        self._last_preview = now
        tmp = self.preview.with_name(self.preview.stem + ".tmp.jpg")
        Image.fromarray(gray).save(tmp, quality=80)
        # Atomic, so the dashboard never reads half a file. On Windows the swap fails while the
        # dashboard has the old file open; retry briefly, then skip this preview (the next one
        # comes a second later). A preview must never stop the camera.
        for _ in range(5):
            try:
                tmp.replace(self.preview)
                return
            except PermissionError:
                time.sleep(0.02)

    def _settle(self) -> float:
        """Wait until the scene is still for ``still_s`` (at most ``settle_max_s``)."""
        if self.on_status:
            self.on_status("motion - hold still...")
        gate = MotionGate(self.motion_threshold / 2)  # stricter: small jitter counts as moving
        start = time.monotonic()
        still_since: float | None = None
        while (now := time.monotonic()) - start < self.settle_max_s:
            if gate(self.read_gray()):
                still_since = None
            elif gate.prev is not None:
                still_since = still_since or now
                if now - still_since >= self.still_s:
                    break
        return time.monotonic() - start

    def __iter__(self) -> Iterator[Event]:
        n = 0
        while not self.max_events or n < self.max_events:
            gray = self.read_gray()
            self._save_preview(gray)
            if self.gate(gray):
                n += 1
                self._settle()
                yield Event(f"motion_{n}", self.capture_burst(), meta={"trigger": "motion"})
                time.sleep(self.rearm)
                self.gate.prev = None

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=2.0)
        self.cap.release()
