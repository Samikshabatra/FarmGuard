"""Whole camera-trap bursts for event-level evaluation.

The training index samples single frames, so a held-out "sequence" usually has one frame and the
2-of-3 vote can never fire. This module takes sequences from one split of the manifest, finds
every frame of those sequences in the LILA index and builds an event table for replay. Only
sequences already in the chosen split are used, so no frame comes from a training camera.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from farmguard.config import class_names
from farmguard.data.download import local_name
from farmguard.data.lila_index import KEEP_COLS
from farmguard.data.taxonomy import map_classes

EVENT_DIR = "events"  # sibling frames are cached under images_dir/events/


def seq_key(df: pd.DataFrame) -> pd.Series:
    """Globally unique sequence key (sequence ids are only unique within a dataset)."""
    return df["dataset_name"].astype(str) + "|" + df["sequence_id"].astype(str)


def pick_seed_sequences(
    manifest: pd.DataFrame, split: str, max_per_class: int, seed: int
) -> pd.DataFrame:
    """One row per sequence of ``split``, at most ``max_per_class`` sequences per class.

    Returns:
        Columns ``seq``, ``group``, ``seed_class`` (the class of the frame that was sampled).
    """
    df = manifest[(manifest["split"] == split) & manifest["sequence_id"].notna()]
    df = df.assign(seq=seq_key(df)).drop_duplicates("seq")
    rng = np.random.default_rng(seed)
    df = df.iloc[rng.permutation(len(df))]
    df = df.groupby("fg_class", sort=False).head(max_per_class)
    return df.rename(columns={"fg_class": "seed_class"})[["seq", "group", "seed_class"]]


def scan_sequences(zip_path: Path, keys: set[str], chunksize: int = 500_000) -> pd.DataFrame:
    """All LILA rows whose (dataset, sequence) key is in ``keys``."""
    datasets = {k.split("|", 1)[0] for k in keys}
    parts = []
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.endswith(".csv"))
        with zf.open(member) as f:
            header = pd.read_csv(f, nrows=0).columns
        usecols = [c for c in KEEP_COLS if c in header]
        with zf.open(member) as f:
            reader = pd.read_csv(f, usecols=usecols, chunksize=chunksize, dtype=str)
            for chunk in tqdm(reader, desc="scanning LILA for sequence frames", unit="chunk"):
                chunk = chunk[chunk["dataset_name"].isin(datasets)]
                chunk = chunk[seq_key(chunk).isin(keys)]
                if len(chunk):
                    parts.append(chunk)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=usecols)


def build_event_table(
    rows: pd.DataFrame,
    seeds: pd.DataFrame,
    manifest: pd.DataFrame,
    cfg: dict[str, Any],
    frames_per_event: int,
) -> pd.DataFrame:
    """Turn raw LILA rows of the seed sequences into a replayable event table.

    Each event keeps its first ``frames_per_event`` frames (the trap's burst). Its label is the
    most alarming class among those frames; events whose frames map to no model class are
    dropped. Frames already downloaded for training/val reuse their cached file.

    Returns:
        One row per frame with ``sequence_id`` (event key), ``frame_num``, ``fg_class`` (event
        label), ``frame_class``, ``image_key``, ``local_path``, ``group``, ``split``, ``datetime``.
    """
    url_col = cfg["data"]["url_column"]
    level = {c["name"]: c["alert_level"] for c in cfg["classes"]}
    df = rows[rows[url_col].notna()].copy()
    df["frame_class"] = map_classes(df, cfg["taxonomy_rules"])
    df["_prio"] = df["frame_class"].map(level).fillna(-1)
    # One row per image: a multi-label image keeps its most alarming label.
    df = df.sort_values("_prio", ascending=False).drop_duplicates(url_col)
    df["seq"] = seq_key(df)
    df["_frame"] = pd.to_numeric(df["frame_num"], errors="coerce")
    df = df.sort_values(["seq", "_frame", url_col])
    df = df.groupby("seq", sort=False).head(frames_per_event)

    known = df[df["frame_class"].isin(class_names(cfg))]
    best = known.sort_values("_prio", ascending=False).drop_duplicates("seq")
    df = df.merge(best[["seq", "frame_class"]].rename(columns={"frame_class": "fg_class"}), "inner")
    df = df.merge(seeds[["seq", "group", "seed_class"]], on="seq", how="inner")

    cached = manifest.set_index("image_key")["local_path"]
    df["image_key"] = df[url_col]
    df["local_path"] = df["image_key"].map(cached)
    new = df["local_path"].isna()
    df.loc[new, "local_path"] = [str(Path(EVENT_DIR) / local_name(k)) for k in df.loc[new, url_col]]
    df["split"] = "event"
    df["sequence_id"] = df["seq"]
    df["frame_class"] = df["frame_class"].fillna("unmapped")
    cols = [
        "sequence_id",
        "frame_num",
        "fg_class",
        "frame_class",
        "seed_class",
        "image_key",
        url_col,
        "local_path",
        "group",
        "split",
        "dataset_name",
        "location_id",
        "datetime",
    ]
    return df[[c for c in cols if c in df.columns]].reset_index(drop=True)
