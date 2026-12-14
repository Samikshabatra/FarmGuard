"""Alert outputs on the laptop side: event log (read by the dashboard), Telegram photo, siren.

Telegram credentials come from environment variables, never from code or config files:
    FARMGUARD_TG_TOKEN   bot token from @BotFather
    FARMGUARD_TG_CHAT    your chat id
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image

LEVEL_TEXT = {3: "CRITICAL", 2: "WARNING", 1: "LOG", 0: "-"}


class EventLog:
    """Append-only JSONL log + latest frame snapshots for the dashboard."""

    def __init__(self, out_dir: Path) -> None:
        self.dir = out_dir
        (self.dir / "snapshots").mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "events.jsonl"

    def write(self, record: dict[str, Any], frame: np.ndarray | None = None) -> None:
        record = {"ts": time.time(), **record}
        if frame is not None:
            name = f"{int(record['ts'] * 1000)}.jpg"
            Image.fromarray(frame).save(self.dir / "snapshots" / name, quality=85)
            self._save_latest(frame)
            record["snapshot"] = name
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def _save_latest(self, frame: np.ndarray) -> None:
        """Atomic swap of ``latest.jpg``; on Windows it fails while the dashboard has the file
        open, so retry briefly, then skip (the snapshot itself is already saved)."""
        tmp = self.dir / "latest.tmp.jpg"
        Image.fromarray(frame).save(tmp, quality=85)
        for _ in range(5):
            try:
                tmp.replace(self.dir / "latest.jpg")
                return
            except PermissionError:
                time.sleep(0.02)


class TelegramNotifier:
    """Send alert photos to the farmer's phone via a Telegram bot."""

    API = "https://api.telegram.org/bot{token}/{method}"

    def __init__(self, token: str, chat_id: str) -> None:
        self.token, self.chat_id = token, chat_id

    @classmethod
    def from_env(cls) -> TelegramNotifier | None:
        token, chat = os.environ.get("FARMGUARD_TG_TOKEN"), os.environ.get("FARMGUARD_TG_CHAT")
        return cls(token, chat) if token and chat else None

    def send_photo(self, caption: str, frame: np.ndarray) -> bool:
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, "JPEG", quality=85)
        try:
            r = requests.post(
                self.API.format(token=self.token, method="sendPhoto"),
                data={"chat_id": self.chat_id, "caption": caption},
                files={"photo": ("alert.jpg", buf.getvalue(), "image/jpeg")},
                timeout=15,
            )
            return r.ok
        except requests.RequestException:
            return False


SIREN_RATE = 22050


def siren_wave(level: int, seconds: float, rate: int = SIREN_RATE) -> np.ndarray:
    """A continuous siren as int16 samples at full scale.

    Critical (3, elephant): "wail", a pitch sweeping 600-1500 Hz and back every 1.2 s.
    Warning (2, boar/deer/monkey): two-tone "hi-lo", 960 Hz / 770 Hz alternating every 0.35 s.
    Clipping a boosted sine gives the harsh, loud timbre of a real siren.
    """
    t = np.arange(int(seconds * rate)) / rate
    if level >= 3:
        freq = 1050 + 450 * np.sin(2 * np.pi * t / 1.2 - np.pi / 2)
    else:
        freq = np.where((t // 0.35) % 2 == 0, 960.0, 770.0)
    phase = 2 * np.pi * np.cumsum(freq) / rate
    wave = np.clip(2.5 * np.sin(phase), -1.0, 1.0)
    fade = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.02)  # 20 ms ramps: no clicks
    return (wave * fade * 32000).astype(np.int16)


class Siren:
    """Laptop siren for warning-or-worse alerts (Windows only; silent elsewhere).

    Plays asynchronously, so the camera and the board never wait for it. Durations come from
    the config (``edge.siren_seconds``). A new alert does not cut a siren of a higher level
    that is still sounding; an equal or higher level restarts it.
    """

    def __init__(self, seconds: dict[int, float], cache_dir: Path | None = None) -> None:
        import tempfile
        import wave

        self.seconds = {int(k): float(v) for k, v in seconds.items()}
        self.dir = cache_dir or Path(tempfile.gettempdir()) / "farmguard_sirens"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.files: dict[int, Path] = {}
        for level, secs in self.seconds.items():
            path = self.dir / f"siren_level{level}_{secs:g}s.wav"
            if not path.exists():
                with wave.open(str(path), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(SIREN_RATE)
                    w.writeframes(siren_wave(level, secs).tobytes())
            self.files[level] = path
        self._until, self._level = 0.0, 0

    def play(self, level: int) -> bool:
        """Start the siren for ``level``. Returns True if it started."""
        if sys.platform != "win32" or level not in self.files:
            return False
        now = time.monotonic()
        if now < self._until and level < self._level:
            return False
        import winsound

        winsound.PlaySound(str(self.files[level]), winsound.SND_FILENAME | winsound.SND_ASYNC)
        self._until, self._level = now + self.seconds[level], level
        return True

    def stop(self) -> None:
        """Silence the siren (the dashboard's Acknowledge button)."""
        if sys.platform == "win32":
            import winsound

            winsound.PlaySound(None, 0)
        self._until, self._level = 0.0, 0
