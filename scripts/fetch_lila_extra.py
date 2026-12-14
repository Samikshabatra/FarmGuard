"""Add targeted LILA images on top of the main index (2026-12-04: real deer).

Why: the deer_antelope class came almost entirely from Snapshot Serengeti savanna shots (39%
blue wildebeest, then gazelles, mostly small and far away), so the model never learned what a
deer looks like and close-up deer photos scored deer <= 0.20. This pulls real deer (family
Cervidae) from LILA datasets with many cameras, plus empty and other-animal frames from the
same new cameras, so "this camera" cannot stand in for "deer".

Quotas are per (dataset, class) in ``data.lila_extra.quotas``. Selection is deterministic
(the same hash order as the main index), capped per camera location for variety, and never
repeats an image the main index already has. Splits are assigned in ``prepare_dataset.py``:
a location already in the main split keeps that split, new locations get their own.

Usage:
    python scripts/fetch_lila_extra.py --config configs/res112_deer.yaml
"""

from __future__ import annotations

import argparse
import copy
import sys
import zipfile

import pandas as pd
from tqdm import tqdm

from farmguard.config import load_config, resolve
from farmguard.data.download import download_all
from farmguard.data.lila_index import KEEP_COLS, filter_chunk

OVERSAMPLE = 20  # candidates kept per (dataset, class) during the pass, before location caps


def select(
    candidates: pd.DataFrame,
    quotas: dict[str, dict[str, int]],
    per_location: int,
    priority: dict[str, int],
) -> pd.DataFrame:
    """Resolve multi-label images, cap per location, take each (dataset, class) quota."""
    df = candidates.assign(_prio=candidates["fg_class"].map(priority))
    df = df.sort_values(["image_key", "_prio"], ascending=[True, False]).drop_duplicates(
        "image_key"
    )
    df["group"] = (
        df["dataset_name"].astype(str)
        + "/"
        + df["location_id"].fillna("seq:" + df["sequence_id"].astype(str)).astype(str)
    )
    df = df.sort_values("hash").groupby(["fg_class", "group"], sort=False).head(per_location)
    quota = pd.Series(
        [
            quotas.get(ds, {}).get(cls, 0)
            for ds, cls in zip(df["dataset_name"], df["fg_class"], strict=True)
        ],
        index=df.index,
    )
    rank = df.groupby(["dataset_name", "fg_class"], sort=False).cumcount()
    return df[rank < quota].drop(columns=["_prio"]).reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true", help="select and print counts only")
    args = ap.parse_args()
    cfg = load_config(args.config)
    xcfg = cfg["data"]["lila_extra"]
    quotas: dict[str, dict[str, int]] = xcfg["quotas"]
    excluded = {s.lower() for s in xcfg.get("exclude_common_names", [])}
    wanted = {(ds, cls) for ds, q in quotas.items() for cls, n in q.items() if n > 0}

    sub = copy.deepcopy(cfg)
    sub["data"]["datasets"] = list(quotas)
    have = set(
        pd.read_csv(resolve(cfg, cfg["data"]["downloaded_csv"]), usecols=["image_key"])["image_key"]
    )
    zip_path = resolve(cfg, cfg["data"]["raw_dir"]) / "lila_image_urls_and_labels.csv.zip"
    kept: list[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.endswith(".csv"))
        with zf.open(member) as f:
            header = pd.read_csv(f, nrows=0).columns
        with zf.open(member) as f:
            reader = pd.read_csv(
                f, usecols=[c for c in KEEP_COLS if c in header], chunksize=500_000, dtype=str
            )
            for chunk in tqdm(reader, desc="LILA index", unit="chunk"):
                c = filter_chunk(chunk, sub)
                pairs = zip(c["dataset_name"], c["fg_class"], strict=True)
                want = pd.Series([(ds, cls) in wanted for ds, cls in pairs], index=c.index)
                c = c[want & ~c["image_key"].isin(have)]
                c = c[~c["common_name"].fillna("").str.lower().isin(excluded)]
                kept.append(c)
                # Bound memory: keep only the smallest hashes per (dataset, class).
                pool = pd.concat(kept)
                kept = [
                    g.nsmallest(quotas[ds].get(cls, 0) * OVERSAMPLE, "hash")
                    for (ds, cls), g in pool.groupby(["dataset_name", "fg_class"])
                ]
    priority = {c["name"]: c["alert_level"] for c in cfg["classes"]}
    picked = select(pd.concat(kept), quotas, xcfg["max_per_location_per_class"], priority)
    print(pd.crosstab(picked["dataset_name"], picked["fg_class"], margins=True).to_string())
    print(picked.groupby("fg_class")["group"].nunique().rename("locations").to_string())
    print(picked[picked["fg_class"] == "deer_antelope"]["common_name"].value_counts().to_string())
    if args.dry_run:
        return 0

    out = download_all(picked, cfg, resolve(cfg, cfg["data"]["images_dir"]))
    dest = resolve(cfg, xcfg["csv"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    ok = out["ok"].astype(bool)
    print(f"{ok.sum()} ok / {len(out)} -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
