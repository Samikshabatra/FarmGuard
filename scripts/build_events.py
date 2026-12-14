"""Fetch every frame of held-out camera-trap sequences, for event-level (2-of-3 vote) replay.

Usage:
    python scripts/build_events.py --config configs/baseline.yaml
then:
    python scripts/simulate.py --config configs/baseline.yaml --event-set --events 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from farmguard.config import load_config, resolve
from farmguard.data.dataset import add_night_flag
from farmguard.data.download import download_all
from farmguard.data.events import build_event_table, pick_seed_sequences, scan_sequences


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ecfg = cfg["events"]

    manifest = pd.read_csv(resolve(cfg, cfg["data"]["manifest"]), dtype={"sequence_id": str})
    seeds = pick_seed_sequences(manifest, ecfg["split"], ecfg["max_per_class"], cfg["seed"])
    print(f"{len(seeds)} seed sequences from split '{ecfg['split']}'")

    zip_path = resolve(cfg, cfg["data"]["raw_dir"]) / Path(cfg["data"]["lila_index_url"]).name
    rows = scan_sequences(zip_path, set(seeds["seq"]))
    table = build_event_table(rows, seeds, manifest, cfg, cfg["edge"]["vote_window"])

    out_path = resolve(cfg, ecfg["manifest"])
    previous = pd.read_csv(out_path, dtype={"image_key": str}) if out_path.exists() else None
    if previous is None:  # frames reused from training/val carry their night proxy here
        previous = pd.read_csv(resolve(cfg, cfg["data"]["downloaded_csv"]), dtype=str)
        previous["is_gray"] = previous["is_gray"].str.lower().map({"true": True, "false": False})
    table = download_all(table, cfg, resolve(cfg, cfg["data"]["images_dir"]), previous)
    failed = set(table.loc[~table["ok"].astype(bool), "sequence_id"])
    table = table[~table["sequence_id"].isin(failed)].copy()  # replay only complete bursts
    table["is_night"] = add_night_flag(table, tuple(cfg["data"]["night_hours"]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)
    per_event = table.groupby("sequence_id").agg(cls=("fg_class", "first"), n=("image_key", "size"))
    print(f"\n{len(per_event)} events ({len(failed)} dropped: a frame failed) -> {out_path}")
    print(pd.crosstab(per_event["cls"], per_event["n"], margins=True).to_string())
    changed = (table.drop_duplicates("sequence_id").eval("fg_class != seed_class")).mean()
    print(f"events whose label differs from the sampled frame: {changed:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
