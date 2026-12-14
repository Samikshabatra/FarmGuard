"""Turn downloaded images into the training arrays and tf.data pipelines."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from farmguard.config import class_names
from farmguard.data.preprocess import to_model_input
from farmguard.data.split import assign_group_splits, check_split
from farmguard.data.taxonomy import is_night_hour


def add_night_flag(df: pd.DataFrame, night_hours: tuple[int, int]) -> pd.Series:
    """Night = timestamp in the night window; fall back to the grayscale (IR) proxy."""
    stamps = df["datetime"] if "datetime" in df else pd.Series(None, index=df.index, dtype=object)
    # Local wall-clock hour: keep "YYYY-MM-DD HH:MM:SS" and drop any UTC offset, so sources
    # with mixed offsets (iNaturalist) parse, and night means night where the photo was taken.
    local = stamps.astype("string").str.slice(0, 19).str.replace("T", " ", regex=False)
    hours = pd.to_datetime(local, errors="coerce", format="mixed").dt.hour
    by_time = hours.map(lambda h: is_night_hour(h, night_hours))
    # True/"True" count as gray; False, "False" and unknown (NaN) do not.
    gray = df.get("is_gray", pd.Series(False, index=df.index)).astype(str).str.lower() == "true"
    return by_time.where(by_time.notna(), gray).astype(bool)


def _labelled(rows: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    df = rows[rows["ok"].astype(bool)].copy()
    # e.g. {deer_antelope: deer}: older sources' class names onto this config's classes.
    df["fg_class"] = df["fg_class"].replace(cfg["data"].get("class_aliases") or {})
    df["is_night"] = add_night_flag(df, tuple(cfg["data"]["night_hours"]))
    names = class_names(cfg)
    df["label"] = df["fg_class"].map({n: i for i, n in enumerate(names)})
    return df[df["label"].notna()].astype({"label": int})


def _cap_train(df: pd.DataFrame, caps: dict[str, int]) -> pd.DataFrame:
    """Drop train rows beyond ``caps[common_name]`` (deterministic: smallest hash kept)."""
    if not caps or "common_name" not in df:
        return df
    name = df["common_name"].fillna("").str.lower()
    drop = pd.Series(False, index=df.index)
    for cname, n in caps.items():
        rows = df[(name == cname.lower()) & (df["split"] == "train")]
        drop[rows.sort_values("hash").index[int(n) :]] = True
    return df[~drop]


def build_manifest(
    downloaded: pd.DataFrame,
    cfg: dict[str, Any],
    extras: list[tuple[pd.DataFrame, str]] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Keep successful downloads, flag night frames, assign location splits.

    Args:
        downloaded: LILA rows (``downloaded.csv``).
        cfg: Experiment config.
        extras: Extra sources as ``(rows, split)``; ``split`` is ``"auto"`` or a fixed split
            name such as ``"train"``. With ``"auto"``, rows from a location (``group``) that
            is already split keep that split (no camera in two splits); the other locations
            get their own seeded grouped split. LILA's location split is identical with or
            without extras.

    ``data.main_keep_classes`` keeps only those LILA classes (after the split is assigned).
    ``data.train_caps`` (``{common_name: n}``) keeps at most ``n`` LILA train rows of that
    name (smallest ``hash``); val and test are never trimmed.

    Returns:
        The manifest and a list of split problems (empty when the split is healthy).
    """
    fractions, seed = cfg["data"]["split_fractions"], cfg["seed"]
    # Split all LILA rows first, then filter: the location split never depends on which
    # classes a config models (labels are assigned after the split for the same reason).
    df = downloaded[downloaded["ok"].astype(bool)].copy()
    df["split"] = assign_group_splits(df, fractions, seed)
    # Every location's split, from all rows (before any class filter or cap).
    known = df.drop_duplicates("group").set_index("group")["split"]
    keep = cfg["data"].get("main_keep_classes")
    if keep:
        df = df[df["fg_class"].isin(keep)]
    df = _labelled(df, cfg)
    df = _cap_train(df, cfg["data"].get("train_caps") or {})
    parts = [df]
    for rows, how in extras or []:
        # Split before labelling too, so an extra source splits the same way whichever classes
        # a config models (otherwise eval images of one model could be train images of another).
        e = rows[rows["ok"].astype(bool)].copy()
        if how == "auto":
            e["split"] = e["group"].map(known)
            new = e["split"].isna()
            if new.any():
                e.loc[new, "split"] = assign_group_splits(e[new], fractions, seed)
            known = (
                pd.concat([known, e.drop_duplicates("group").set_index("group")["split"]])
                .groupby(level=0)
                .first()
            )
        else:
            e["split"] = how
        parts.append(_labelled(e, cfg))
    df = pd.concat(parts, ignore_index=True)
    problems = check_split(df, cfg["data"]["min_per_class_eval"])
    cols = [
        "image_key",
        "local_path",
        "fg_class",
        "label",
        "split",
        "group",
        "dataset_name",
        "location_id",
        "sequence_id",
        "frame_num",
        "datetime",
        "is_night",
        "common_name",
    ]
    return df[[c for c in cols if c in df.columns]].reset_index(drop=True), problems


def build_arrays(manifest: pd.DataFrame, images_dir: Path, input_size: int) -> dict[str, Any]:
    """Load every image once through ``to_model_input`` (the exact on-device preprocessing)."""
    out: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        part = manifest[manifest["split"] == split]
        x = np.zeros((len(part), input_size, input_size), dtype=np.uint8)
        for i, rel in enumerate(tqdm(part["local_path"], desc=f"arrays/{split}")):
            with Image.open(images_dir / rel) as im:
                x[i] = to_model_input(im, input_size)
        out[f"x_{split}"] = x
        out[f"y_{split}"] = part["label"].to_numpy(dtype=np.int64)
        out[f"night_{split}"] = part["is_night"].to_numpy(dtype=bool)
        out[f"idx_{split}"] = part.index.to_numpy(dtype=np.int64)  # row in manifest
    return out


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    """Load the cached ``.npz`` produced by ``build_arrays``."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def class_weights(y: np.ndarray, n_classes: int) -> dict[int, float]:
    """Inverse-frequency weights so rare classes like elephant are not ignored.

    Normalized so the sample-weighted average is 1 (the loss scale stays unchanged).
    """
    counts = np.bincount(y, minlength=n_classes).astype(float)
    counts[counts == 0] = 1.0
    w = counts.sum() / (n_classes * counts)
    return {i: float(v) for i, v in enumerate(w)}


def make_tf_dataset(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    training: bool,
    aug_cfg: dict[str, Any] | None,
    seed: int,
):  # -> tf.data.Dataset (TF imported lazily)
    """uint8 frames -> normalized float batches, with IR-style augmentation when training."""
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((x[..., None], y))
    if training:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda a, b: (tf.cast(a, tf.float32), b), num_parallel_calls=tf.data.AUTOTUNE)
    if training and aug_cfg:
        aug = build_augmenter(aug_cfg, x.shape[1], seed)
        ds = ds.batch(batch_size).map(lambda a, b: (aug(a), b), num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.batch(batch_size)
    ds = ds.map(lambda a, b: (a / 127.5 - 1.0, b), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_augmenter(aug_cfg: dict[str, Any], size: int, seed: int) -> Callable[[Any], Any]:
    """Augmentation on 0-255 grayscale batches: geometry, IR gamma/contrast, sensor noise.

    Returns a function for use inside ``tf.data.map``. It is a plain function rather than a
    ``keras.Sequential`` so it works with any Keras backend: Keras preprocessing layers switch
    to TensorFlow inside tf.data, while a custom Layer would be run by the active backend
    (e.g. PyTorch) and fail on graph tensors.
    """
    import keras
    import tensorflow as tf

    lo, hi = aug_cfg["gamma_range"]
    noise = float(aug_cfg["noise_std"])

    layers: list[keras.layers.Layer] = []
    if aug_cfg.get("flip"):
        layers.append(keras.layers.RandomFlip("horizontal", seed=seed))
    layers += [
        keras.layers.RandomZoom(aug_cfg["zoom"], seed=seed, fill_mode="reflect"),
        keras.layers.RandomTranslation(
            aug_cfg["translate"], aug_cfg["translate"], seed=seed, fill_mode="reflect"
        ),
        keras.layers.RandomBrightness(aug_cfg["brightness"], value_range=(0, 255), seed=seed),
        keras.layers.RandomContrast(aug_cfg["contrast"], value_range=(0, 255), seed=seed),
    ]

    def ir_style(x: Any) -> Any:
        """Random gamma + gaussian noise, like cheap IR sensors at night."""
        b = tf.shape(x)[0]
        gamma = tf.exp(tf.random.uniform([b, 1, 1, 1], np.log(lo), np.log(hi), seed=seed))
        x = 255.0 * tf.pow(tf.clip_by_value(x / 255.0, 1e-6, 1.0), gamma)
        x = x + tf.random.normal(tf.shape(x), stddev=noise, seed=seed)
        return tf.clip_by_value(x, 0.0, 255.0)

    night_cfg = aug_cfg.get("night")

    def night(x: Any) -> Any:
        """Turn a share of (clear, daytime) frames into IR-camera-at-night look-alikes."""
        n = night_cfg
        b = tf.shape(x)[0]
        on = tf.cast(tf.random.uniform([b, 1, 1, 1], seed=seed) < n["p"], tf.float32)
        lo_d, hi_d = n["darken"]
        dark = x * tf.random.uniform([b, 1, 1, 1], lo_d, hi_d, seed=seed)
        # Flash/IR hot-spot: bright centre falling off towards the edges.
        r = tf.linspace(-1.0, 1.0, size)
        rr = tf.sqrt(r[None, :] ** 2 + r[:, None] ** 2)[None, :, :, None] / np.sqrt(2.0)
        lo_f, hi_f = n["falloff"]
        fall = tf.random.uniform([b, 1, 1, 1], lo_f, hi_f, seed=seed)
        dark = dark * (1.0 - fall * rr)
        blurred = tf.nn.avg_pool2d(dark, 3, 1, "SAME")
        use_blur = tf.cast(tf.random.uniform([b, 1, 1, 1], seed=seed) < n["blur_p"], tf.float32)
        dark = use_blur * blurred + (1.0 - use_blur) * dark
        dark = dark + tf.random.normal(tf.shape(x), stddev=float(n["noise_std"]), seed=seed)
        return tf.clip_by_value(on * dark + (1.0 - on) * x, 0.0, 255.0)

    def augment(x: Any) -> Any:
        x = tf.ensure_shape(x, [None, size, size, 1])
        for layer in layers:
            x = layer(x, training=True)
        if night_cfg:
            x = night(x)
        return ir_style(x)

    return augment
