"""Make "photo on a phone held up to the webcam" training frames (see farmguard.data.composite).

Backgrounds: your own webcam frames, plus COCO people/rooms when ``coco_backgrounds`` is set.
Photos: images of each class from one split of the manifest. Each composite is labelled with its
photo's class. ``data.composites`` (train-split photos and backgrounds) is for training;
``data.composites_val`` (val-split photos and COCO backgrounds, no webcam frames) is only for
scoring with compare_models.py. The test split is never used.

Usage:
    python scripts/make_composites.py --config configs/res112_phone.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from farmguard.config import class_names, load_config, resolve
from farmguard.data.composite import CompositeConfig, compose, zoom
from farmguard.data.preprocess import to_model_input, to_stored


def visible_crops(
    paths: list[Path], cls: str, n: int, ccfg: dict, cfg: dict, look: CompositeConfig, rng
) -> list[Image.Image]:
    """``n`` zoomed photos in which the ``checker`` model sees the labelled animal.

    Photo labels cover the whole photo (and some show only tracks, droppings or antlers), so a
    blind zoom often shows no animal at all. Each photo gets a few random zooms; a zoom is
    usable only if the checker gives its class at least ``min_score``.
    """
    import keras

    from farmguard.training.trainer import best_model_path

    check_cfg = load_config(resolve(cfg, f"configs/{ccfg['checker']}.yaml"))
    model = keras.models.load_model(best_model_path(check_cfg))
    size, target = check_cfg["model"]["input_size"], class_names(check_cfg).index(cls)
    tries = ccfg.get("zooms_per_photo", 4)
    good: list[Image.Image] = []
    for start in range(0, len(paths), 128):
        crops = []
        for path in paths[start : start + 128]:
            photo = Image.open(path).convert("L")
            crops += [zoom(photo, look, rng) for _ in range(tries)]
        x = np.stack([to_model_input(c, size) for c in crops])[..., None]
        score = model.predict(x.astype("float32") / 127.5 - 1.0, verbose=0)[:, target]
        good += [c for c, p in zip(crops, score, strict=True) if p >= ccfg["min_score"]]
    print(f"{cls}: {len(good)} of {len(paths) * tries} zooms show the animal")
    order = rng.permutation(len(good))
    return [good[i] for i in order[:n]]


def make(cfg: dict, ccfg: dict) -> None:
    """Write one set of composites and its CSV."""
    split = ccfg.get("split", "train")
    if split == "test":
        raise ValueError("composites must not use the test split")
    images = resolve(cfg, cfg["data"]["images_dir"])
    size = tuple(cfg["data"]["stored_size"])
    rng = np.random.default_rng(cfg["seed"])

    source = pd.read_csv(resolve(cfg, ccfg["photo_manifest"]), low_memory=False)
    source = source[(source["split"] == split) & (source["dataset_name"] != "webcam")]
    bg_paths: list[str] = []
    if split == "train":  # the webcam frames belong to the training split
        webcam = pd.read_csv(resolve(cfg, cfg["data"]["webcam_csv"]))
        webcam = webcam[webcam["ok"].astype(bool)]
        bg_paths += list(webcam[webcam["fg_class"].isin(ccfg["background_classes"])]["local_path"])
    n_coco = ccfg.get("coco_backgrounds", 0)
    if n_coco:
        coco = source[
            (source["dataset_name"] == "COCO 2017")
            & source["fg_class"].isin(ccfg["background_classes"])
        ]
        bg_paths += list(
            coco.sample(min(n_coco, len(coco)), random_state=cfg["seed"])["local_path"]
        )
    backgrounds = [Image.open(images / p.replace("\\", "/")).convert("L") for p in bg_paths]
    photos = source
    if ccfg.get("photo_datasets"):
        photos = source[source["dataset_name"].isin(ccfg["photo_datasets"])]

    folder = ccfg.get("dir", "composite")
    out_dir = images / folder
    rows = []
    ranges = {k: tuple(v) if isinstance(v, list) else v for k, v in ccfg.get("look", {}).items()}
    look = CompositeConfig(roi=cfg["edge"].get("demo_roi", 0.6), **ranges)
    for cls, n in ccfg["per_class"].items():
        pool = photos[photos["fg_class"] == cls]
        seed = int(rng.integers(1 << 31))
        (out_dir / cls).mkdir(parents=True, exist_ok=True)
        if ccfg.get("checker") and cls in ccfg["checked_classes"]:
            picks = pool.sample(frac=1.0, random_state=seed)["local_path"]
            paths = [images / Path(str(rel).replace("\\", "/")) for rel in picks]
            shown = visible_crops(paths, cls, n, ccfg, cfg, look, rng)
        else:
            picks = pool.sample(n=min(n, len(pool)), random_state=seed)["local_path"]
            shown = [Image.open(images / Path(str(rel).replace("\\", "/"))) for rel in picks]
        for i, photo in enumerate(tqdm(shown, desc=f"{folder}/{cls}")):
            bg = backgrounds[int(rng.integers(len(backgrounds)))]
            frame = to_stored(compose(bg, photo, rng, look), size)
            local = f"{folder}/{cls}/{i:04d}.jpg"
            frame.save(images / local, "JPEG", quality=90)
            rows.append(
                {
                    "dataset_name": "composite",
                    "image_key": local,
                    "fg_class": cls,
                    "group": folder,
                    "local_path": local,
                    "ok": True,
                    "is_gray": False,
                    "common_name": f"phone photo: {cls}",
                }
            )
    dest = resolve(cfg, ccfg["csv"])
    pd.DataFrame(rows).to_csv(dest, index=False)
    print(f"{len(rows)} composites -> {dest}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    for key in ("composites", "composites_val"):
        if cfg["data"].get(key):
            make(cfg, cfg["data"][key])
    return 0


if __name__ == "__main__":
    sys.exit(main())
