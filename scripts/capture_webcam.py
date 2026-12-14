"""Record labelled training frames from the laptop webcam (e.g. you = human, the room = empty).

Frames are stored like LILA's (grayscale, 256x192) under data/images/webcam/<label>/ and
appended to data.webcam_csv. They go to the training split only (see the config's
extra_sources), because frames from one session are near-duplicates of each other.

Usage (stop the live demo first: only one program can use the webcam):
    python scripts/capture_webcam.py --config configs/res112_human.yaml --label human --n 150
    python scripts/capture_webcam.py --config configs/res112_human.yaml --label empty --n 100
Move around, turn, walk in and out of view while it records.
"""

from __future__ import annotations

import argparse
import sys
import time

import pandas as pd
from PIL import Image

from farmguard.config import class_names, load_config, resolve
from farmguard.data.preprocess import to_stored


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n", type=int, default=150, help="frames to record")
    ap.add_argument("--interval", type=float, default=0.4, help="seconds between frames")
    ap.add_argument("--countdown", type=int, default=5)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.label not in class_names(cfg):
        sys.exit(f"--label must be one of {class_names(cfg)}")

    import cv2

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit("Cannot open the webcam (is the live demo still running?)")
    session = time.strftime("%Y%m%d-%H%M%S")
    images_dir = resolve(cfg, cfg["data"]["images_dir"])
    out_dir = images_dir / "webcam" / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    size = tuple(cfg["data"]["stored_size"])
    for s in range(args.countdown, 0, -1):
        print(f"recording '{args.label}' in {s}...", flush=True)
        time.sleep(1)
    rows = []
    try:
        for i in range(args.n):
            ok, frame = cap.read()
            if not ok:
                continue
            rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            rel = f"webcam/{args.label}/{session}_{i:04d}.jpg"
            to_stored(rgb, size).save(images_dir / rel, "JPEG", quality=90)
            rows.append(
                {
                    "dataset_name": "webcam",
                    "image_key": rel,
                    "fg_class": args.label,
                    "group": f"webcam/{session}",
                    "local_path": rel,
                    "datetime": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "ok": True,
                    "is_gray": False,
                }
            )
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{args.n}", flush=True)
            time.sleep(args.interval)
    finally:
        cap.release()
    dest = resolve(cfg, cfg["data"]["webcam_csv"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(dest) if dest.exists() else None
    table = pd.concat([old, pd.DataFrame(rows)]) if old is not None else pd.DataFrame(rows)
    table.to_csv(dest, index=False)
    print(f"Saved {len(rows)} '{args.label}' frames; {dest} now has {len(table)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
