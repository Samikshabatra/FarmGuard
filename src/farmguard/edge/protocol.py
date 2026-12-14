"""Laptop <-> ESP32 serial protocol.

Laptop -> board (binary):   0xFA 0xCE | flags (1 byte) | frame (S*S bytes, uint8 grayscale)
    flags bit0 = new event: board clears its vote window before this frame.
    flags bit1 = bench: cooldowns reset at each new event and no Telegram (fast dataset replay).
Board -> laptop (text lines):
    {"t":"res","cls":0,"label":"elephant","p":0.91,"votes":2,"alert":1,"level":3,"us":812345}
    {"t":"ready",...} at boot, {"t":"touch"} when the touch pin (PIR stand-in) is touched,
    {"t":"tg","ok":1} after a Telegram attempt, {"t":"err","msg":"..."} on errors.
Non-JSON lines are boot noise / debug logs and are ignored.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

SYNC = b"\xfa\xce"
FLAG_NEW_EVENT = 0x01
FLAG_BENCH = 0x02


def encode_frame(frame_u8: np.ndarray, new_event: bool, bench: bool = False) -> bytes:
    """Pack one frame for the board."""
    if frame_u8.dtype != np.uint8 or frame_u8.ndim != 2:
        raise ValueError("frame must be a 2-D uint8 array")
    flags = (FLAG_NEW_EVENT if new_event else 0) | (FLAG_BENCH if bench else 0)
    return SYNC + bytes([flags]) + frame_u8.tobytes()


def parse_line(line: bytes | str) -> dict[str, Any] | None:
    """Parse one line from the board; ``None`` for anything that is not a JSON object."""
    text = line.decode("utf-8", errors="replace") if isinstance(line, bytes) else line
    text = text.strip()
    if not text.startswith("{"):
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None
