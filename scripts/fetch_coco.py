"""Add people (and people-free scenes) from COCO 2017, since LILA withholds every human photo.

* ``human``: images with a clearly visible person (largest non-crowd person box covers at least
  ``data.coco.min_person_area`` of the image).
* ``empty``: images with no person at all. Without these, "COCO photo style" alone would mean
  human (the same camera-style shortcut the trial run learned from LILA).
* Any image containing an animal is skipped in both sets, so a COCO elephant or dog can never
  be labelled human or empty.

Selection is deterministic (seeded hash order). Images are stored like LILA's (grayscale,
256x192). The split is assigned later by ``prepare_dataset.py``, separately from LILA's, so
LILA's existing location split does not move.

Usage:
    python scripts/fetch_coco.py --config configs/res112_human.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from collections import defaultdict

import pandas as pd

from farmguard.config import load_config, resolve
from farmguard.data.download import download_all

ANNOTATIONS = "annotations/instances_train2017.json"


def rank(image_id: int, seed: int) -> str:
    return hashlib.sha1(f"{seed}|coco|{image_id}".encode()).hexdigest()


def select(coco: dict, n_human: int, n_empty: int, min_area: float, seed: int) -> pd.DataFrame:
    """Pick person / no-person images (no animals) from a COCO instances file."""
    cats = {c["id"]: c for c in coco["categories"]}
    person = next(cid for cid, c in cats.items() if c["name"] == "person")
    animals = {cid for cid, c in cats.items() if c["supercategory"] == "animal"}
    has_person: set[int] = set()
    has_animal: set[int] = set()
    person_area: dict[int, float] = defaultdict(float)
    for a in coco["annotations"]:
        img = a["image_id"]
        if a["category_id"] == person:
            has_person.add(img)
            if not a["iscrowd"]:
                person_area[img] = max(person_area[img], a["bbox"][2] * a["bbox"][3])
        elif a["category_id"] in animals:
            has_animal.add(img)
    rows = []
    for im in coco["images"]:
        i = im["id"]
        if i in has_animal:
            continue
        if i in has_person:
            if person_area[i] / (im["width"] * im["height"]) < min_area:
                continue
            cls = "human"
        else:
            cls = "empty"
        rows.append(
            {"image_id": i, "fg_class": cls, "url": im["coco_url"], "file": im["file_name"]}
        )
    df = pd.DataFrame(rows)
    df["rank"] = [rank(i, seed) for i in df["image_id"]]
    df = df.sort_values("rank")
    return pd.concat(
        [df[df["fg_class"] == "human"].head(n_human), df[df["fg_class"] == "empty"].head(n_empty)]
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ccfg = cfg["data"]["coco"]
    with zipfile.ZipFile(resolve(cfg, ccfg["annotations_zip"])) as z, z.open(ANNOTATIONS) as f:
        coco = json.load(f)
    picked = select(
        coco, ccfg["human_images"], ccfg["empty_images"], ccfg["min_person_area"], cfg["seed"]
    )
    del coco
    print(picked["fg_class"].value_counts().to_string())

    url_col = cfg["data"]["url_column"]
    index = pd.DataFrame(
        {
            "dataset_name": "COCO 2017",
            url_col: picked["url"].to_numpy(),
            "image_key": picked["url"].to_numpy(),
            "image_id": picked["image_id"].astype(str).to_numpy(),
            "fg_class": picked["fg_class"].to_numpy(),
            "group": ["COCO/" + str(i) for i in picked["image_id"]],  # one image = one group
            "local_path": [
                f"coco/{c}/{f}" for c, f in zip(picked["fg_class"], picked["file"], strict=True)
            ],
        }
    )
    out = download_all(index, cfg, resolve(cfg, cfg["data"]["images_dir"]))
    dest = resolve(cfg, ccfg["csv"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    ok = out["ok"].astype(bool)
    print(f"{ok.sum()} ok / {len(out)} -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
