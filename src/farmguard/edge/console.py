"""Web dashboard backend: turns the simulator's event logs into JSON for dashboard/web/.

Standard library only. Listens on 127.0.0.1, because the photos come from your own camera.

    GET  /api/state                     camera status, model in use, version of the event list
    GET  /api/events                    camera events of the last days, newest first
    GET  /photo/<session>/<name>.jpg    one snapshot
    POST /api/note                      acknowledge, save or review an event
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
from collections.abc import Callable
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

SESSION = re.compile(r"\d{8}-\d{6}")
PHOTO = re.compile(r"/photo/(\d{8}-\d{6})/(\d+\.jpg)")
LABELS = {"deer_antelope": "deer"}  # name used by the first models
REVIEWS = {"elephant", "deer", "human", "empty"}
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
}
MAX_BODY = 4096


def read_json(path: Path) -> dict[str, Any]:
    """The JSON object in ``path``; empty if it is missing or only half written."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def group_events(session: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge per-frame records into one entry per event, newest first.

    The entry describes the frame that raised the strongest alert, or the last frame if the
    event raised none.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault(r["event"], []).append(r)
    out = []
    for name, rows in groups.items():
        alerts = [r for r in rows if r["alert"]]
        key = max(alerts, key=lambda r: r["level"]) if alerts else rows[-1]
        photo = key.get("snapshot") or next(
            (r["snapshot"] for r in reversed(rows) if r.get("snapshot")), None
        )
        out.append(
            {
                "session": session,
                "event": name,
                "ts": key["ts"],
                "label": LABELS.get(key["label"], key["label"]),
                "p": key["p"],
                "alert": bool(alerts),
                "level": key["level"] if alerts else 0,
                "photo": f"/photo/{session}/{photo}" if photo else None,
                "frames": [
                    {"label": LABELS.get(r["label"], r["label"]), "p": r["p"], "us": r["us"]}
                    for r in rows
                ],
            }
        )
    return sorted(out, key=lambda e: e["ts"], reverse=True)


class EventStore:
    """Reads runs/live/*/events.jsonl and keeps the user's notes in <session>/notes.json."""

    def __init__(self, root: Path, history_days: int | None = None) -> None:
        self.root = root
        self.history_days = history_days  # today included; None = everything
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[int, list[dict[str, Any]]]] = {}

    def _since(self) -> datetime | None:
        """Midnight at the start of the oldest day to show."""
        if self.history_days is None:
            return None
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        return today - timedelta(days=self.history_days - 1)

    def _sessions(self) -> list[Path]:
        if not self.root.exists():
            return []
        since = self._since()
        # A run that started the evening before may reach into the oldest day.
        first = (since - timedelta(days=1)).strftime("%Y%m%d") if since else ""
        return [p for p in self.root.iterdir() if SESSION.fullmatch(p.name) and p.name >= first]

    def current(self) -> Path | None:
        """Folder of the session that is running now, or ran last."""
        try:
            name = (self.root / "CURRENT").read_text(encoding="utf-8").strip()
        except OSError:
            return None
        return self.root / name if SESSION.fullmatch(name) else None

    def _session_events(self, folder: Path) -> list[dict[str, Any]]:
        path = folder / "events.jsonl"
        try:
            size = path.stat().st_size
        except OSError:
            return []
        hit = self._cache.get(folder.name)
        if hit and hit[0] == size:
            return hit[1]
        records = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except ValueError:  # the simulator is writing this line right now
                continue
        # Replay runs know the true label: those are benchmarks, not visits to the field.
        live = not records or records[0].get("true") is None
        events = group_events(folder.name, records) if live else []
        self._cache[folder.name] = (size, events)
        return events

    def events(self) -> list[dict[str, Any]]:
        """Camera events inside the history window with the user's notes, newest first."""
        since = self._since()
        oldest = since.timestamp() if since else 0.0
        with self._lock:
            out = []
            for folder in self._sessions():
                found = self._session_events(folder)
                notes = read_json(folder / "notes.json") if found else {}
                out += [
                    {**e, "note": notes.get(e["event"], {})} for e in found if e["ts"] >= oldest
                ]
        return sorted(out, key=lambda e: e["ts"], reverse=True)

    def version(self) -> str:
        """Changes whenever an event or a note is added, and at midnight."""
        total, latest = 0, 0
        for folder in self._sessions():
            for name in ("events.jsonl", "notes.json"):
                try:
                    s = (folder / name).stat()
                except OSError:
                    continue
                total += s.st_size
                latest = max(latest, s.st_mtime_ns)
        return f"{self._since()}-{total}-{latest}"

    def set_note(self, session: str, event: str, changes: dict[str, Any]) -> dict[str, Any]:
        """Update one event's note. Raises ValueError on anything unexpected."""
        for key, value in changes.items():
            ok = (key in ("ack", "saved") and isinstance(value, bool)) or (
                key == "review" and (value is None or value in REVIEWS)
            )
            if not ok:
                raise ValueError(f"unknown note: {key}")
        with self._lock:
            folder = self.root / session
            if not SESSION.fullmatch(session) or not folder.is_dir():
                raise ValueError("unknown session")
            if event not in {e["event"] for e in self._session_events(folder)}:
                raise ValueError("unknown event")
            path = folder / "notes.json"
            notes = read_json(path)
            note = {**notes.get(event, {}), **changes}
            notes[event] = {k: v for k, v in note.items() if v not in (None, False)}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(notes, indent=1), encoding="utf-8")
            tmp.replace(path)
            return notes[event]


def _direct(view_url: str) -> str:
    """Skip Windows' slow IPv6 attempt for ``localhost`` (about a second per call)."""
    return view_url.replace("//localhost", "//127.0.0.1")


def live_state(view_url: str | None) -> dict[str, Any]:
    """What the simulator's live view reports, or offline."""
    if view_url:
        try:
            with urllib.request.urlopen(f"{_direct(view_url)}state.json", timeout=1) as r:
                return {"online": True, **json.load(r)}
        except (OSError, ValueError):
            pass
    return {"online": False}


def silence_siren(view_url: str | None) -> bool:
    """Ask the simulator to stop the laptop siren."""
    if not view_url:
        return False
    req = urllib.request.Request(
        f"{_direct(view_url)}silence", method="POST", headers={"X-FarmGuard": "1"}
    )
    try:
        with urllib.request.urlopen(req, timeout=1) as r:
            return r.status == 204
    except OSError:
        return False


def build_state(store: EventStore, site: dict[str, Any]) -> dict[str, Any]:
    """Everything the page polls once a second."""
    folder = store.current()
    info = read_json(folder / "session.json") if folder else {}
    return {
        "now": time.time(),
        "site": site,
        "session": {"id": folder.name if folder else None, **info},
        "live": live_state(info.get("view_url")),
        "version": store.version(),
    }


def make_handler(
    store: EventStore,
    web: Path,
    site: dict[str, Any],
    silence: Callable[[str | None], bool] = silence_siren,
) -> type[BaseHTTPRequestHandler]:
    """Request handler bound to one event store and one folder of static files."""
    static = {f"/{p.name}": p for p in web.iterdir() if p.suffix in CONTENT_TYPES}
    static["/"] = web / "index.html"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: object) -> None:
            pass

        def _send(self, code: int, body: bytes, kind: str, cache: str = "no-store") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: Any, code: int = 200) -> None:
            self._send(code, json.dumps(data).encode(), "application/json")

        def _local(self) -> bool:
            """Refuse other host names, so a web page cannot read the photos via DNS tricks."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host in ("localhost", "127.0.0.1"):
                return True
            self._json({"error": "open http://localhost instead"}, 403)
            return False

        def do_GET(self) -> None:  # noqa: N802 - http.server API name
            if not self._local():
                return
            path = urlparse(self.path).path
            photo = PHOTO.fullmatch(path)
            if path == "/api/state":
                self._json(build_state(store, site))
            elif path == "/api/events":
                self._json(store.events())
            elif photo:
                file = store.root / photo[1] / "snapshots" / photo[2]
                if file.is_file():
                    self._send(200, file.read_bytes(), "image/jpeg", "private, max-age=86400")
                else:
                    self._json({"error": "photo not found"}, 404)
            elif path in static:
                file = static[path]
                self._send(200, file.read_bytes(), CONTENT_TYPES[file.suffix], "no-cache")
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802 - http.server API name
            if not self._local():
                return
            # Browsers cannot send JSON to another origin without a preflight we never answer.
            kind = (self.headers.get("Content-Type") or "").split(";")[0]
            size = int(self.headers.get("Content-Length") or 0)
            if self.path != "/api/note" or kind != "application/json" or size > MAX_BODY:
                self._json({"error": "bad request"}, 400)
                return
            try:
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("expected an object")
                changes = {k: body[k] for k in body if k not in ("session", "event")}
                note = store.set_note(str(body["session"]), str(body["event"]), changes)
            except (ValueError, KeyError) as e:
                self._json({"error": str(e)}, 400)
                return
            if changes.get("ack"):
                folder = store.current()
                info = read_json(folder / "session.json") if folder else {}
                silence(info.get("view_url"))
            self._json(note)

    return Handler


def serve(root: Path, web: Path, site: dict[str, Any], port: int) -> ThreadingHTTPServer:
    """Create the dashboard server (call ``serve_forever`` on the result)."""
    store = EventStore(root, site.get("history_days"))
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(store, web, site))
    server.daemon_threads = True
    return server
