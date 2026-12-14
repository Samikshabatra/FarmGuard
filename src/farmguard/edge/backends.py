"""Where inference happens: on the laptop (INT8 TFLite) or on the ESP32 over USB serial.

Both return the same reply dict, so the simulator does not care which one is plugged in.
"""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from farmguard.edge.policy import AlertPolicy
from farmguard.edge.protocol import encode_frame, parse_line
from farmguard.export.c_header import model_id


def board_model_problem(ready: dict[str, Any] | None, tflite_bytes: bytes) -> str | None:
    """Why the board is not running exactly this ``.tflite``, or ``None`` if it is."""
    on_board = (ready or {}).get("model_id")
    if on_board == model_id(tflite_bytes):
        return None
    name = (ready or {}).get("model", "an older firmware that does not name its model")
    return f"the ESP32 runs {name} (id {on_board}), expected id {model_id(tflite_bytes)}"


class Backend(Protocol):
    """Runs one frame through model + alert policy."""

    def process(self, frame_u8: np.ndarray, new_event: bool, bench: bool = False) -> dict: ...

    def poll(self) -> list[dict[str, Any]]: ...

    def close(self) -> None: ...


class LocalBackend:
    """Laptop-only: INT8 model + the Python twin of the firmware's alert policy."""

    def __init__(self, tflite_path: Path, cfg: dict[str, Any]) -> None:
        from farmguard.export.tflite_export import Int8Model

        self.model = Int8Model(tflite_path.read_bytes())
        self.policy = AlertPolicy.from_config(cfg)

    def process(self, frame_u8: np.ndarray, new_event: bool, bench: bool = False) -> dict:
        if new_event:
            self.policy.reset()
            if bench:  # bench: cooldowns reset per event (one alert per class per event)
                self.policy.last_alert.clear()
        t0 = time.perf_counter()
        probs = self.model.predict_one(frame_u8)
        us = int((time.perf_counter() - t0) * 1e6)
        d = self.policy.update(probs)
        return {
            "t": "res",
            "cls": d.cls,
            "label": d.label,
            "p": round(d.conf, 3),
            "votes": d.votes,
            "alert": int(d.alert),
            "level": d.level,
            "us": us,
        }

    def poll(self) -> list[dict[str, Any]]:
        return []

    def close(self) -> None:
        pass


class SerialBackend:
    """Hardware-in-the-loop: the ESP32 runs the model and decides; the laptop only feeds frames."""

    def __init__(
        self, port: str, baud: int, boot_timeout_s: float = 10.0, replug_timeout_s: float = 300.0
    ) -> None:
        import serial

        self.port, self.baud, self.replug_timeout_s = port, baud, replug_timeout_s
        self.ser = serial.Serial(port, baud, timeout=0.1)
        self.pending: list[dict[str, Any]] = []
        self.ready = self._wait_for("ready", boot_timeout_s)
        if self.ready is None:
            # Board may already be running (no auto-reset): ask it to announce itself.
            self.ser.write(b"?")
            self.ready = self._wait_for("ready", 3.0)
        if self.ready is None:
            raise TimeoutError(f"No READY line from ESP32 on {port}. Is farmguard_esp32 flashed?")

    def _read_json(self, timeout_s: float) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            line = self.ser.readline()
            if not line:
                continue
            msg = parse_line(line)
            if msg is not None:
                return msg
        return None

    def _wait_for(self, kind: str, timeout_s: float) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            msg = self._read_json(deadline - time.monotonic())
            if msg is None:
                return None
            if msg.get("t") == kind:
                return msg
            self.pending.append(msg)  # e.g. a touch event that arrived meanwhile
        return None

    def process(
        self, frame_u8: np.ndarray, new_event: bool, bench: bool = False, retries: int = 1
    ) -> dict:
        """Send one frame, return the board's result.

        A USB hiccup or brown-out can drop bytes mid-frame, and the board has also been seen to
        hang outright during long live runs. If it does not answer, the laptop first pings it
        (``?`` -> READY, which also resynchronises its frame parser); if that fails too, it
        hard-resets the board through the USB-serial RTS line (as the uploader does) and waits
        for READY. Then it resends the frame, up to ``retries`` times.
        """
        # Inference is ~0.6 s; only a Telegram send over WiFi can take longer.
        answer_s = 15.0 if self.ready and self.ready.get("wifi") else 3.0
        import serial

        for attempt in range(retries + 1):
            try:
                self.ser.reset_input_buffer()
                self.ser.write(encode_frame(frame_u8, new_event, bench))
                self.ser.flush()
                msg = self._wait_for("res", answer_s)
            except (serial.SerialException, OSError) as exc:
                # The USB link itself went away (cable knocked, board browned out and
                # re-enumerated): wait for the port to come back, reopen it, resend.
                self._reopen(exc)
                continue
            if msg is not None:
                return msg
            if attempt < retries and not self._recover():
                break
        errors = [m for m in self.pending if m.get("t") == "err"]
        raise TimeoutError(f"ESP32 did not answer. Last errors: {errors[-3:]}")

    def _reopen(self, exc: Exception) -> None:
        """Wait (up to ``replug_timeout_s``) for the port to reappear, reopen, wait for READY."""
        import serial

        print(f"[serial] lost {self.port} ({exc}); waiting for the board to come back...")
        with contextlib.suppress(serial.SerialException, OSError):
            self.ser.close()
        deadline = time.monotonic() + self.replug_timeout_s
        while time.monotonic() < deadline:
            try:
                self.ser = serial.Serial(self.port, self.baud, timeout=0.1)
            except (serial.SerialException, OSError):
                time.sleep(1.0)
                continue
            ready = self._wait_for("ready", 10.0)  # opening the port resets the board
            if ready is None:
                self.ser.write(b"?")
                ready = self._wait_for("ready", 3.0)
            if ready is not None:
                self.ready = ready
                print(f"[serial] {self.port} back: board ready")
                return
        raise TimeoutError(f"{self.port} did not come back within {self.replug_timeout_s:.0f} s")

    def _recover(self) -> bool:
        """Ping, then hard-reset if needed. True once the board reports READY again."""
        print("[serial] ESP32 did not answer; re-syncing")
        time.sleep(1.2)  # let a half-read frame hit the board's 1 s readBytes timeout
        self.ser.reset_input_buffer()
        self.ser.write(b"?")
        if self._wait_for("ready", 2.0) is not None:
            return True
        print("[serial] no answer to ping; resetting the ESP32")
        self.ser.dtr = False
        self.ser.rts = True  # EN low = reset
        time.sleep(0.1)
        self.ser.rts = False
        ready = self._wait_for("ready", 10.0)
        if ready is not None:
            self.ready = ready
        return ready is not None

    def poll(self) -> list[dict[str, Any]]:
        """Board-originated messages (touch trigger, Telegram status) since the last call."""
        while self.ser.in_waiting:
            msg = self._read_json(0.05)
            if msg is not None:
                self.pending.append(msg)
        out, self.pending = self.pending, []
        return out

    def close(self) -> None:
        self.ser.close()
