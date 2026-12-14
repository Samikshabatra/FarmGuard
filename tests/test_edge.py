from __future__ import annotations

import re

import numpy as np
import pytest

from farmguard.config import PROJECT_ROOT
from farmguard.edge.policy import AlertPolicy
from farmguard.edge.protocol import FLAG_BENCH, FLAG_NEW_EVENT, SYNC, encode_frame, parse_line
from farmguard.export.c_header import render_header
from farmguard.export.tflite_export import FIRMWARE_OPS, input_lut

INO = PROJECT_ROOT / "firmware" / "farmguard_esp32" / "farmguard_esp32.ino"


def probs(cls: int, p: float, n: int = 6) -> np.ndarray:
    out = np.full(n, (1 - p) / (n - 1))
    out[cls] = p
    return out


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def policy(cfg: dict) -> tuple[AlertPolicy, FakeClock]:
    clock = FakeClock()
    return AlertPolicy.from_config(cfg, clock=clock), clock


def test_two_of_three_votes_needed(policy) -> None:
    pol, _ = policy
    assert not pol.update(probs(0, 0.9)).alert  # 1 vote
    d = pol.update(probs(0, 0.9))  # 2 votes -> alert
    assert d.alert and d.label == "elephant" and d.level == 3 and d.votes == 2


def test_low_confidence_frames_do_not_vote(policy) -> None:
    pol, _ = policy
    pol.update(probs(1, 0.6))  # boar below its 0.70 threshold
    assert not pol.update(probs(1, 0.6)).alert


def test_elephant_threshold_is_lower_than_others(policy) -> None:
    pol, _ = policy
    pol.update(probs(0, 0.55))
    assert pol.update(probs(0, 0.55)).alert  # 0.55 >= elephant threshold 0.50


def test_cooldown_then_rearm(policy) -> None:
    pol, clock = policy
    pol.update(probs(0, 0.9))
    assert pol.update(probs(0, 0.9)).alert
    pol.reset()
    pol.update(probs(0, 0.9))
    assert not pol.update(probs(0, 0.9)).alert  # inside 600 s cooldown
    clock.t += 601
    pol.reset()
    pol.update(probs(0, 0.9))
    assert pol.update(probs(0, 0.9)).alert


def test_ignore_classes_never_alert(policy) -> None:
    pol, _ = policy
    for _ in range(3):
        assert not pol.update(probs(5, 0.99)).alert  # empty


def test_reset_clears_votes(policy) -> None:
    pol, _ = policy
    pol.update(probs(0, 0.9))
    pol.reset()
    assert not pol.update(probs(0, 0.9)).alert


def test_bench_mode_alerts_once_per_class_per_event(cfg: dict) -> None:
    from farmguard.edge.backends import LocalBackend

    backend = LocalBackend.__new__(LocalBackend)  # skip loading a .tflite
    backend.model = type("Stub", (), {"predict_one": staticmethod(lambda f: probs(0, 0.9))})()
    backend.policy = AlertPolicy.from_config(cfg)
    frame = np.zeros((96, 96), np.uint8)
    for _ in range(2):  # two events back to back: each alerts exactly once
        alerts = [backend.process(frame, new_event=(i == 0), bench=True)["alert"] for i in range(3)]
        assert alerts == [0, 1, 0]


def test_protocol_roundtrip() -> None:
    frame = np.arange(96 * 96, dtype=np.uint32).astype(np.uint8).reshape(96, 96)
    pkt = encode_frame(frame, new_event=True, bench=True)
    assert pkt[:2] == SYNC and pkt[2] == FLAG_NEW_EVENT | FLAG_BENCH
    assert pkt[3:] == frame.tobytes() and len(pkt) == 3 + 9216
    with pytest.raises(ValueError):
        encode_frame(frame.astype(np.float32), True)
    assert parse_line(b'{"t":"res","cls":0}\n') == {"t": "res", "cls": 0}
    assert parse_line(b"ets Jun  8 2016 boot noise") is None
    assert parse_line("{broken") is None


def test_input_lut_matches_formula() -> None:
    lut = input_lut(scale=2 / 255, zero_point=-1)
    assert lut.dtype == np.int8 and lut.shape == (256,)
    assert np.all(np.diff(lut.astype(int)) >= 0)
    assert lut[0] == -128 and lut[255] >= 126  # float32 rounding, same on the ESP32
    assert lut[128] in (-1, 0)


def test_firmware_registers_exactly_the_exported_ops() -> None:
    adds = re.findall(r"resolver\.Add(\w+)\(\)", INO.read_text(encoding="utf-8"))
    snake = {re.sub(r"(?<=[a-z])(?=[A-Z0-9])", "_", a).upper() for a in adds}  # Conv2D->CONV_2D
    assert snake == set(FIRMWARE_OPS)
    assert f"MicroMutableOpResolver<{len(adds)}>" in INO.read_text(encoding="utf-8")


def test_header_carries_policy(cfg: dict) -> None:
    text = render_header(bytes(range(40)), cfg, ["CONV_2D"], "meta")
    assert "kNumClasses = 6" in text
    assert '"elephant"' in text and "kInputBytes = 9216" in text
    assert "kVotesNeeded = 2" in text and "kCooldownMs = 600000UL" in text
    assert "model_tflite_len = 40" in text
    assert "0.500f" in text  # elephant threshold


class FakeCapture:
    """Stand-in for cv2.VideoCapture: frame k is a BGR image filled with value k."""

    def __init__(self, *_: object) -> None:
        self.k = 0

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV API name
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        import time

        time.sleep(0.005)
        self.k = min(self.k + 1, 250)
        return True, np.full((48, 64, 3), self.k, dtype=np.uint8)

    def release(self) -> None:
        pass


def test_camera_returns_newest_frame_never_twice(monkeypatch, tmp_path) -> None:
    import time

    import cv2

    from farmguard.edge.sources import CameraSource

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    cam = CameraSource(0, preview=tmp_path / "latest.jpg", preview_every_s=0.0)
    try:
        first = int(cam.read_gray()[0, 0])
        time.sleep(0.2)  # ~40 frames arrive while the "board" is busy
        second = int(cam.read_gray()[0, 0])
        third = int(cam.read_gray()[0, 0])
        assert second - first > 10  # skipped the backlog: newest frame, not the next queued one
        assert third > second  # never the same frame twice
        cam._save_preview(cam.latest)
        assert (tmp_path / "latest.jpg").exists()
    finally:
        cam.close()


def test_center_crop_keeps_middle() -> None:
    from farmguard.edge.sources import center_crop

    a = np.arange(100 * 200).reshape(100, 200)
    c = center_crop(a, 0.5)
    assert c.shape == (50, 100)
    assert c[0, 0] == a[25, 50]
    assert center_crop(a, 1.0) is a


def test_siren_waves_have_requested_length_and_differ() -> None:
    from farmguard.edge.alerts import SIREN_RATE, siren_wave

    crit, warn = siren_wave(3, 7.0), siren_wave(2, 5.0)
    assert len(crit) == 7 * SIREN_RATE and len(warn) == 5 * SIREN_RATE
    assert np.abs(crit).max() > 30000  # loud: near full scale
    assert not np.array_equal(crit[: len(warn)], warn)  # elephant and warning sound different


def test_camera_waits_for_still_picture_before_burst(monkeypatch) -> None:
    import cv2

    from farmguard.edge.sources import CameraSource

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)  # frames change by 1 grey level: still
    cam = CameraSource(0, still_s=0.2, settle_max_s=2.0)
    try:
        waited = cam._settle()
        assert 0.2 <= waited < 1.0  # returned once still, well before the cap
    finally:
        cam.close()


class FlakyPort:
    """Fake serial port: the first write fails like an unplugged USB cable, later ones work."""

    opened = 0
    writes_failed = 0

    def __init__(self, port: str, baud: int, timeout: float) -> None:
        FlakyPort.opened += 1
        self.lines = [b'{"t":"ready","wifi":0}\n']
        self.dtr = self.rts = False
        self.in_waiting = 0

    def readline(self) -> bytes:
        return self.lines.pop(0) if self.lines else b""

    def write(self, data: bytes) -> None:
        import serial

        if FlakyPort.writes_failed == 0 and data != b"?":
            FlakyPort.writes_failed += 1
            raise serial.SerialException("WriteFile failed (device unplugged)")
        if data != b"?":
            self.lines.append(b'{"t":"res","label":"elephant","p":0.9}\n')

    def flush(self) -> None:
        pass

    def reset_input_buffer(self) -> None:
        pass

    def close(self) -> None:
        pass


def test_serial_backend_reopens_port_after_usb_drop(monkeypatch) -> None:
    import serial

    from farmguard.edge.backends import SerialBackend

    monkeypatch.setattr(serial, "Serial", FlakyPort)
    monkeypatch.setattr("farmguard.edge.backends.time.sleep", lambda s: None)
    b = SerialBackend("COM9", 115200)
    r = b.process(np.zeros((112, 112), np.uint8), new_event=True)
    assert r["label"] == "elephant"
    assert FlakyPort.opened == 2  # reopened once after the drop


def test_preview_save_skips_when_dashboard_holds_the_file(monkeypatch, tmp_path) -> None:
    from pathlib import Path

    import cv2

    from farmguard.edge.sources import CameraSource

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)

    def locked(self, target):  # Windows: target open in another process
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(Path, "replace", locked)
    cam = CameraSource(0, preview=tmp_path / "latest.jpg", preview_every_s=0.0)
    try:
        cam._save_preview(np.zeros((48, 64), np.uint8))  # must not raise
    finally:
        cam.close()


def test_board_must_run_the_configured_model(cfg: dict) -> None:
    from farmguard.edge.backends import board_model_problem
    from farmguard.export.c_header import model_id

    model = bytes(range(40))
    assert f'kModelId = "{model_id(model)}"' in render_header(model, cfg, ["CONV_2D"], "meta")
    assert board_model_problem({"model": "new", "model_id": model_id(model)}, model) is None
    old = board_model_problem({"model": "old", "model_id": model_id(b"old")}, model)
    assert old is not None and "old" in old
    assert board_model_problem({"t": "ready"}, model) is not None  # firmware without an id


def test_only_the_current_model_writes_the_firmware_header() -> None:
    from farmguard.config import PROJECT_ROOT, load_config

    firmware = "firmware/farmguard_esp32/model_data.h"
    current = load_config(PROJECT_ROOT / "configs" / "current.yaml")
    assert current["export"]["header_path"] == firmware
    for path in (PROJECT_ROOT / "configs").glob("*.yaml"):
        cfg = load_config(path)
        if cfg.get("export", {}).get("header_path") == firmware:
            assert cfg["experiment"] == current["experiment"], path.name


def test_live_view_keeps_every_camera_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    from farmguard.edge import liveview

    now = [100.0]
    monkeypatch.setattr(liveview.time, "monotonic", lambda: now[0])
    view = liveview.LiveView(port=0)
    frame = np.zeros((48, 64, 3), np.uint8)
    for i in range(30):  # a 30 fps camera whose frames come up to 4 ms early or late
        now[0] = 100.0 + i / 30 + (0.004 if i % 2 else -0.004)
        view.push(frame)
    view.close()
    assert view._seq == 30
