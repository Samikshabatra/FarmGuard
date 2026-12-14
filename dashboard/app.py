"""FarmGuard live dashboard (the "farmhouse gateway" screen).

Run:  .venv/Scripts/python.exe -m streamlit run dashboard/app.py
Reads the event log that scripts/simulate.py writes to runs/live/<session>/.
"""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1] / "runs" / "live"
LEVEL_TEXT = {3: "CRITICAL", 2: "WARNING", 1: "LOG", 0: "-"}


def is_up(url: str) -> bool:
    """True if the simulator's live video is being served."""
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", urlparse(url).port or 80)) == 0


st.set_page_config(page_title="FarmGuard", layout="wide")
st.title("FarmGuard - night field monitor")

pointer = ROOT / "CURRENT"
if not pointer.exists():
    st.info("No session yet. Start scripts/simulate.py.")
    st.stop()
session = ROOT / pointer.read_text(encoding="utf-8").strip()
log_path = session / "events.jsonl"
rows = (
    [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines()]
    if log_path.exists()
    else []
)
df = pd.DataFrame(rows)
info: dict = {}
info_path = session / "session.json"
if info_path.exists():
    info = json.loads(info_path.read_text(encoding="utf-8"))
    place = "ESP32" if info["backend"] == "serial" else "laptop"
    st.caption(f"Model: {info['model']} - running on {place}")

left, right = st.columns([1, 1])
with left:
    view_url = info.get("view_url")
    live = bool(view_url) and is_up(view_url)
    st.subheader("Live camera" if live else "Latest frame")
    if live:  # smooth video straight from the simulator; the rest of the page refreshes every 2 s
        st.markdown(
            f'<img src="{view_url}stream" style="width:100%" alt="live camera">',
            unsafe_allow_html=True,
        )
    elif (session / "latest.jpg").exists():
        st.image(str(session / "latest.jpg"), use_container_width=True)
    if len(df):
        last = df.iloc[-1]
        st.metric("Last prediction", f"{last['label']}", f"p={last['p']:.2f}")
with right:
    st.subheader("Alerts")
    alerts = df[df["alert"] == 1] if len(df) else df
    c1, c2, c3 = st.columns(3)
    c1.metric("Frames", len(df))
    c2.metric("Alerts", len(alerts))
    c3.metric("Mean latency (ms)", f"{df['us'].mean() / 1000:.0f}" if len(df) else "-")
    if len(alerts):
        view = alerts.assign(
            time=pd.to_datetime(alerts["ts"], unit="s").dt.strftime("%H:%M:%S"),
            level=alerts["level"].map(LEVEL_TEXT),
        )[["time", "label", "p", "level", "event"]].iloc[::-1]
        st.dataframe(view, hide_index=True, use_container_width=True)
        latest_alert = alerts.iloc[-1]
        if isinstance(latest_alert.get("snapshot"), str):
            st.image(
                str(session / "snapshots" / latest_alert["snapshot"]),
                caption=f"Last alert: {latest_alert['label']}",
                width=320,
            )

if len(df):
    st.subheader("Detections by class")
    st.bar_chart(df.groupby("label").size())

st.caption(f"Session {session.name} - refreshes every 2 s")
time.sleep(2)
st.rerun()
