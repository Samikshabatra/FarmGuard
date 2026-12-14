"""Build a filtered, class-balanced image index from LILA's master CSV in one streaming pass.

LILA publishes ``lila_image_urls_and_labels.csv.zip``: one row per (image, label) across every
LILA camera-trap dataset, with taxonomy columns. The file is several GB unzipped, so we stream
it in chunks and keep a deterministic bottom-K hash sample per class (order independent, so the
same config always yields the same index).
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from farmguard.data.taxonomy import map_classes

TAXONOMY_COLS = ["original_label", "common_name", "species", "genus", "family", "order", "class"]
KEEP_COLS = [
    "dataset_name",
    "url_gcp",
    "url_aws",
    "url_azure",
    "image_id",
    "sequence_id",
    "location_id",
    "frame_num",
    "datetime",
    "annotation_level",
    *TAXONOMY_COLS,
]
HASH_KEY = "farmguard0000000"  # fixed 16-byte key => stable hashes across runs/machines
OVERSAMPLE = 4  # keep K*OVERSAMPLE per class during the pass, cap per location afterwards


def _row_hash(keys: pd.Series) -> pd.Series:
    return pd.util.hash_pandas_object(keys, index=False, hash_key=HASH_KEY).astype("uint64")


def _bottom_k(df: pd.DataFrame, k_per_class: dict[str, int]) -> pd.DataFrame:
    """Keep the K*OVERSAMPLE smallest hashes per (class, dataset).

    Per dataset rather than per class, so a class dominated by one huge dataset (empty frames
    from Snapshot Serengeti) still keeps candidates from every other dataset for matching.
    """
    parts = [
        g.nsmallest(k_per_class.get(str(cls), 0) * OVERSAMPLE, "hash")
        for (cls, _ds), g in df.groupby(["fg_class", "dataset_name"], sort=False)
    ]
    return pd.concat(parts) if parts else df.iloc[0:0]


def _take_k(df: pd.DataFrame, k: dict[str, int]) -> pd.DataFrame:
    """Smallest-hash K rows per class."""
    df = df.sort_values("hash")
    rank = df.groupby("fg_class", sort=False).cumcount()
    return df[rank < df["fg_class"].map(lambda c: k.get(str(c), 0))]


def _take_matched(pool: pd.DataFrame, k: int, share: pd.Series) -> pd.DataFrame:
    """Take ``k`` rows split across datasets by ``share`` (a shortfall is not refilled)."""
    quota = (share * k).round().astype(int)
    pool = pool.sort_values("hash")
    rank = pool.groupby("dataset_name", sort=False).cumcount()
    return pool[rank < pool["dataset_name"].map(quota).fillna(0).astype(int)]


def filter_chunk(chunk: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Map classes for one chunk and drop rows that are unmapped or wrongly annotated."""
    levels = set(cfg["data"]["annotation_levels"])
    if "annotation_level" in chunk.columns:
        chunk = chunk[chunk["annotation_level"].astype(str).str.lower().isin(levels)]
    allowed = cfg["data"].get("datasets") or []
    if allowed:
        chunk = chunk[chunk["dataset_name"].isin(allowed)]
    chunk = chunk.assign(fg_class=map_classes(chunk, cfg["taxonomy_rules"]))
    chunk = chunk[chunk["fg_class"].notna()]
    url_col = cfg["data"]["url_column"]
    chunk = chunk[chunk[url_col].notna()]
    return chunk.assign(image_key=chunk[url_col], hash=_row_hash(chunk[url_col]))


def finalize_index(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Resolve multi-label images, cap per location, then take K per class."""
    priority = {c["name"]: c["alert_level"] for c in cfg["classes"]}
    df = df.assign(_prio=df["fg_class"].map(priority))
    # An image with several labels keeps its most alarming class (elephant beats zebra).
    df = df.sort_values(["image_key", "_prio"], ascending=[True, False]).drop_duplicates(
        "image_key"
    )
    df["group"] = (
        df["dataset_name"].astype(str)
        + "/"
        + df["location_id"].fillna("seq:" + df["sequence_id"].astype(str)).astype(str)
    )
    cap = cfg["data"]["max_per_location_per_class"]
    df = df.sort_values("hash").groupby(["fg_class", "group"], sort=False).head(cap)
    k = cfg["data"]["max_per_class"]
    matched = set(cfg["data"].get("match_dataset_mix") or [])
    free = _take_k(df[~df["fg_class"].isin(matched)], k)
    parts = [free]
    if matched:
        # Non-alert classes copy the dataset mix of the alert classes, so "which camera took
        # this" no longer predicts "is there a crop raider in it".
        alert = {c["name"] for c in cfg["classes"] if c["alert_level"] >= 2}
        share = free.loc[free["fg_class"].isin(alert), "dataset_name"].value_counts(normalize=True)
        for cls in sorted(matched):
            pool = df[df["fg_class"] == cls]
            parts.append(_take_matched(pool, int(k.get(cls, 0)), share))
    df = pd.concat(parts)
    return df.drop(columns=["_prio"]).sort_values(["fg_class", "hash"]).reset_index(drop=True)


def build_index(zip_path: Path, cfg: dict[str, Any], chunksize: int = 500_000) -> pd.DataFrame:
    """Stream the LILA master CSV and return the balanced FarmGuard index.

    Args:
        zip_path: Local path of ``lila_image_urls_and_labels.csv.zip``.
        cfg: Experiment config.
        chunksize: Rows per pandas chunk.

    Returns:
        DataFrame with LILA metadata plus ``fg_class``, ``image_key``, ``hash``, ``group``.
    """
    k_per_class: dict[str, int] = cfg["data"]["max_per_class"]
    kept = pd.DataFrame()
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.endswith(".csv"))
        with zf.open(member) as f:
            header = pd.read_csv(f, nrows=0).columns
        usecols = [c for c in KEEP_COLS if c in header]
        missing = {"dataset_name", cfg["data"]["url_column"], "common_name"} - set(usecols)
        if missing:
            raise ValueError(f"LILA CSV is missing expected columns: {sorted(missing)}")
        with zf.open(member) as f:
            reader = pd.read_csv(f, usecols=usecols, chunksize=chunksize, dtype=str)
            for chunk in tqdm(reader, desc="scanning LILA index", unit="chunk"):
                part = filter_chunk(chunk, cfg)
                if len(part):
                    kept = _bottom_k(pd.concat([kept, part]), k_per_class)
    return finalize_index(kept, cfg)
