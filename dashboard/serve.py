"""FarmGuard dashboard: http://localhost:8501

    .venv/Scripts/python.exe dashboard/serve.py

Shows the live camera and the events that scripts/simulate.py writes to runs/live/.
scripts/start_demo.py starts it together with the rest of the demo.
"""

from __future__ import annotations

import argparse
import contextlib

import yaml

from farmguard.config import PROJECT_ROOT
from farmguard.edge.console import serve


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--port", type=int, default=8501)
    args = ap.parse_args()
    site = yaml.safe_load((PROJECT_ROOT / "configs" / "site.yaml").read_text(encoding="utf-8"))
    server = serve(PROJECT_ROOT / "runs" / "live", PROJECT_ROOT / "dashboard/web", site, args.port)
    print(f"Dashboard: http://localhost:{args.port}")
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()


if __name__ == "__main__":
    main()
