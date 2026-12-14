"""Step 2: download indexed images as small grayscale JPEGs (resumable).

Usage:
    python scripts/download_images.py --config configs/baseline.yaml [--limit 500]
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from farmguard.config import class_names, load_config, resolve
from farmguard.data.download import download_all


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=0, help="per-class cap for a quick trial run")
    args = ap.parse_args()
    cfg = load_config(args.config)

    index = pd.read_csv(resolve(cfg, cfg["data"]["index_csv"]), dtype=str)
    index = index[index["fg_class"].isin(class_names(cfg))]  # e.g. human rows: index-only
    if args.limit:
        index = index.groupby("fg_class", group_keys=False).head(args.limit)
    dest = resolve(cfg, cfg["data"]["downloaded_csv"])
    previous = pd.read_csv(dest, dtype={"image_key": str}) if dest.exists() else None
    out = download_all(index, cfg, resolve(cfg, cfg["data"]["images_dir"]), previous)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    ok = out["ok"].astype(bool)
    print(f"{ok.sum()} ok / {len(out)} total -> {dest}")
    if (~ok).any():
        print("Most common errors:")
        print(out.loc[~ok, "error"].str.split(":").str[0].value_counts().head().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
