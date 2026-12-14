"""Dashboard backend: event grouping, notes, access rules and the live view hooks."""

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from farmguard.config import PROJECT_ROOT
from farmguard.edge.console import EventStore, build_state, group_events, serve, silence_siren
from farmguard.edge.liveview import LiveView

SESSION = "20260101-200000"


def record(event, frame, label, alert=0, level=0, true=None, **extra):
    base = {"ts": 1000.0 + frame, "event": event, "frame": frame, "true": true, "label": label}
    return {**base, "p": 0.5 + frame / 10, "alert": alert, "level": level, "us": 589000, **extra}


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / SESSION
    (folder / "snapshots").mkdir(parents=True)
    (folder / "snapshots" / "1001.jpg").write_bytes(b"jpeg")
    rows = [
        record("motion_1", 0, "deer"),
        record("motion_1", 1, "deer", alert=1, level=2, snapshot="1001.jpg"),
        record("motion_1", 2, "empty", snapshot="1002.jpg"),
        record("motion_2", 3, "empty"),
    ]
    text = "\n".join(json.dumps(r) for r in rows)
    (folder / "events.jsonl").write_text(text + '\n{"ts": 12', encoding="utf-8")
    (tmp_path / "CURRENT").write_text(SESSION, encoding="utf-8")
    replay = tmp_path / "20260101-190000"
    replay.mkdir()
    (replay / "events.jsonl").write_text(json.dumps(record("seq", 0, "deer", true="deer")))
    return tmp_path


def test_event_describes_the_frame_that_raised_the_alert():
    rows = [
        record("m", 0, "deer_antelope", alert=1, level=2, snapshot="1.jpg"),
        record("m", 1, "elephant", alert=1, level=3, snapshot="2.jpg"),
        record("m", 2, "empty", snapshot="3.jpg"),
    ]
    (event,) = group_events(SESSION, rows)
    assert (event["label"], event["level"], event["photo"]) == (
        "elephant",
        3,
        f"/photo/{SESSION}/2.jpg",
    )
    assert [f["label"] for f in event["frames"]] == ["deer", "elephant", "empty"]


def test_store_skips_replays_and_half_written_lines(root):
    events = EventStore(root).events()
    assert [(e["event"], e["label"], e["alert"]) for e in events] == [
        ("motion_2", "empty", False),
        ("motion_1", "deer", True),
    ]


def test_notes_are_kept_and_change_the_version(root):
    store = EventStore(root)
    before = store.version()
    store.set_note(SESSION, "motion_1", {"ack": True, "review": "deer"})
    assert store.set_note(SESSION, "motion_1", {"saved": True, "review": None}) == {
        "ack": True,
        "saved": True,
    }
    assert store.version() != before
    assert EventStore(root).events()[1]["note"] == {"ack": True, "saved": True}


def test_history_is_limited_to_the_last_days(tmp_path):
    day = 86400
    noon = time.mktime((*time.localtime()[:3], 12, 0, 0, 0, 0, -1))
    for ago in range(4):
        ts = noon - ago * day
        folder = tmp_path / time.strftime("%Y%m%d-%H%M%S", time.localtime(ts))
        folder.mkdir()
        row = {**record(f"ago_{ago}", 0, "deer"), "ts": ts}
        (folder / "events.jsonl").write_text(json.dumps(row), encoding="utf-8")
    assert [e["event"] for e in EventStore(tmp_path, 2).events()] == ["ago_0", "ago_1"]
    assert [e["event"] for e in EventStore(tmp_path, 1).events()] == ["ago_0"]
    assert len(EventStore(tmp_path).events()) == 4


@pytest.mark.parametrize(
    ("session", "event", "changes"),
    [
        ("../" + SESSION, "motion_1", {"ack": True}),
        (SESSION, "motion_99", {"ack": True}),
        (SESSION, "motion_1", {"ack": "yes"}),
        (SESSION, "motion_1", {"review": "dragon"}),
        (SESSION, "motion_1", {"other": True}),
    ],
)
def test_bad_notes_are_refused(root, session, event, changes):
    with pytest.raises(ValueError):
        EventStore(root).set_note(session, event, changes)


def test_state_without_any_session(tmp_path):
    state = build_state(EventStore(tmp_path / "none"), {"field": "North"})
    assert state["live"] == {"online": False}
    assert state["session"] == {"id": None}


@pytest.fixture
def site(root):
    server = serve(root, PROJECT_ROOT / "dashboard" / "web", {"field": "North"}, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def status(url, body=None, **headers):
    req = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_server_serves_the_page_photos_and_notes(site):
    for path in ("/", "/app.js", "/style.css", "/logo.svg", f"/photo/{SESSION}/1001.jpg"):
        assert status(site + path) == 200, path
    body = json.dumps({"session": SESSION, "event": "motion_1", "ack": True}).encode()
    assert status(f"{site}/api/note", body, **{"Content-Type": "application/json"}) == 200
    with urllib.request.urlopen(f"{site}/api/events", timeout=5) as r:
        assert json.load(r)[1]["note"] == {"ack": True}


def test_server_refuses_other_sites_and_paths(site):
    body = json.dumps({"session": SESSION, "event": "motion_1", "ack": True}).encode()
    assert status(f"{site}/api/note", body, **{"Content-Type": "text/plain"}) == 400
    assert status(f"{site}/api/events", Host="evil.example") == 403
    assert status(f"{site}/photo/{SESSION}/../events.jsonl") == 404
    assert status(f"{site}/api/note", b"[1]", **{"Content-Type": "application/json"}) == 400


def test_live_view_reports_state_and_silences_the_siren():
    view = LiveView(port=0, roi=0.6)
    port = view.server.server_address[1]
    calls = []
    view.on_silence = lambda: calls.append(1)
    try:
        assert view.state()["frame_age"] is None
        view.push(np.zeros((48, 64, 3), np.uint8))
        view.set_alert("ALERT CRITICAL: elephant", 3)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/state.json", timeout=5) as r:
            state = json.load(r)
        assert state["roi"] == 0.6
        assert state["frame_age"] < 5
        assert state["alert"]["level"] == 3
        assert silence_siren(f"http://localhost:{port}/")
        assert status(f"http://127.0.0.1:{port}/silence", b"") == 403  # no FarmGuard header
        assert calls == [1]
    finally:
        view.close()
