"""Start the whole live demo with the model in use (configs/current.yaml): one command.

    .venv/Scripts/python.exe scripts/start_demo.py

Starts the phone slideshow (:8765), the dashboard (:8501) and the live webcam demo (:8766) on the
ESP32. The board is found by its USB chip; simulate.py stops if it holds another model. Without a
board the same model runs on the laptop (then there is no blue LED). Ctrl+C stops everything.
"""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time

from serial.tools import list_ports

from farmguard.config import PROJECT_ROOT, load_config

USB_SERIAL_VIDS = {0x10C4, 0x1A86, 0x0403}  # CP210x, CH340, FTDI: the chips on ESP32 DevKits


def in_use(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def find_board() -> str | None:
    """COM port of the ESP32 DevKit, if one is plugged in."""
    return next((p.device for p in list_ports.comports() if p.vid in USB_SERIAL_VIDS), None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--camera", default="0", help="webcam index or IP Webcam URL")
    ap.add_argument("--laptop", action="store_true", help="run on the laptop, not the ESP32")
    ap.add_argument("--no-siren", action="store_true")
    args = ap.parse_args()
    config = PROJECT_ROOT / "configs" / "current.yaml"
    print(f"Model in use: {load_config(config)['experiment']}")
    if in_use(8766):
        print("A live demo is already running on port 8766; stop it first.")
        return 1

    py = sys.executable
    side = {
        8765: [py, "-m", "http.server", "8765", "--bind", "0.0.0.0"]
        + ["--directory", "runs/demo_slideshow"],
        8501: [py, "-m", "streamlit", "run", "dashboard/app.py"]
        + ["--server.headless", "true", "--server.port", "8501"],
    }
    children = []
    for port, cmd in side.items():
        if in_use(port):
            print(f"Port {port} already in use: keeping what runs there")
        else:
            children.append(subprocess.Popen(cmd, cwd=PROJECT_ROOT))
    board = None if args.laptop else find_board()
    where = ["--backend", "serial", "--port", board] if board else ["--backend", "local"]
    print(f"ESP32 on {board}" if board else "No ESP32: running on the laptop (no blue LED)")
    demo = [py, "scripts/simulate.py", "--config", str(config), *where]
    demo += ["--source", "camera", "--camera", args.camera, "--events", "0", "--roi", "0.6"]
    demo += ["--no-siren"] if args.no_siren else []
    print("Live: http://localhost:8766  Dashboard: http://localhost:8501  Slideshow: port 8765")
    main_proc = subprocess.Popen(demo, cwd=PROJECT_ROOT)
    try:
        while main_proc.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        main_proc.wait(timeout=10)
    finally:
        for c in children:
            c.terminate()
    return main_proc.returncode or 0


if __name__ == "__main__":
    sys.exit(main())
