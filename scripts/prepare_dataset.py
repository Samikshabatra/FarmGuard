"""Step 3: night flags + leak-free location split + cached 96x96 arrays.

Usage:
    python scripts/prepare_dataset.py --config configs/baseline.yaml
    python scripts/prepare_dataset.py --config configs/smoke.yaml --synthetic
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from farmguard.config import class_names, load_config, resolve
from farmguard.data.dataset import build_arrays, build_manifest
from farmguard.data.synthetic import generate


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--synthetic", action="store_true", help="generate synthetic frames first")
    args = ap.parse_args()
    cfg = load_config(args.config)
    images_dir = resolve(cfg, cfg["data"]["images_dir"])
    downloaded_csv = resolve(cfg, cfg["data"]["downloaded_csv"])

    if args.synthetic:
        table = generate(images_dir, class_names(cfg), seed=cfg["seed"])
        downloaded_csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(downloaded_csv, index=False)
        print(f"Generated {len(table)} synthetic frames in {images_dir}")

    downloaded = pd.read_csv(downloaded_csv)
    extras = []
    for src in cfg["data"].get("extra_sources", []):
        path = resolve(cfg, src["csv"])
        if not path.exists():
            print(f"NOTE: extra source {path} not found, skipped")
            continue
        extras.append((pd.read_csv(path, dtype={"image_id": str}), src["split"]))
        print(f"Extra source {path.name}: split={src['split']}")
    manifest, problems = build_manifest(downloaded, cfg, extras)
    for p in problems:
        print("SPLIT WARNING:", p)

    manifest_path = resolve(cfg, cfg["data"]["manifest"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)

    arrays = build_arrays(manifest, images_dir, cfg["model"]["input_size"])
    np.savez_compressed(resolve(cfg, cfg["data"]["arrays"]), **arrays)

    print(f"\nManifest: {manifest_path}  (split seed {cfg['seed']}, grouped by camera location)")
    table = pd.crosstab(manifest["fg_class"], manifest["split"], margins=True)
    print(table.to_string())
    print(f"\nNight frames: {manifest['is_night'].mean():.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
