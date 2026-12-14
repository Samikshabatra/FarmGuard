"""Fetch clear, close photos of elephants and deer (2026-12-05).

Camera-trap frames are often blurry, dark and far away, so the model never saw what an elephant
or a deer clearly looks like. This adds well-lit photos where the animal fills the frame:

* iNaturalist research-grade observations (identity confirmed by the community), openly
  licensed photos only, living animals only (no tracks, scat, bones or carcasses), at most
  ``per_user`` photos per photographer per query. Indian species first (chital, sambar,
  muntjac, nilgai, blackbuck, Asian elephant), plus a few common deer and African elephants.
* COCO 2017 photos whose largest elephant box covers at least ``coco_min_area`` of the image.

Every row keeps its license and photographer. Splits are assigned in prepare_dataset.py, grouped
by photographer (``inat/<user>``) so one person's photo series never spans train and val.

Usage:
    python scripts/fetch_clear_photos.py --config configs/res112_clear.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from collections import Counter

import pandas as pd
import requests

from farmguard.config import load_config, resolve
from farmguard.data.download import download_all

API = "https://api.inaturalist.org/v1/observations"
LICENSES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa,cc-by-nd,cc-by-nc-nd"
# iNaturalist annotation values: 19 = dead; 25-29 = scat / track / bone / molt / egg.
NOT_ALIVE_ORGANISM = "19,25,26,27,28,29"
USER_AGENT = "farmguard-course-project (research use)"


def query_inat(params: dict, quota: int, per_user: int, seen: set[int]) -> list[dict]:
    """Page through observations (newest first) until ``quota`` photos are collected."""
    rows: list[dict] = []
    per_user_count: Counter[int] = Counter()
    id_below = None
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    while len(rows) < quota:
        q = {
            **params,
            "quality_grade": "research",
            "photos": "true",
            "photo_license": LICENSES,
            "without_term_value_id": NOT_ALIVE_ORGANISM,
            "order_by": "id",
            "order": "desc",
            "per_page": 200,
        }
        if id_below:
            q["id_below"] = id_below
        r = session.get(API, params=q, timeout=60)
        r.raise_for_status()
        results = r.json()["results"]
        time.sleep(1.0)  # iNaturalist asks API clients for at most ~1 request per second
        if not results:
            break
        for obs in results:
            id_below = obs["id"]
            photos = [p for p in obs.get("photos") or [] if p.get("license_code")]
            user = obs["user"]["id"]
            if not photos or obs["id"] in seen or per_user_count[user] >= per_user:
                continue
            p = photos[0]
            seen.add(obs["id"])
            per_user_count[user] += 1
            rows.append(
                {
                    "url": p["url"].replace("/square.", "/medium."),
                    "photo_id": p["id"],
                    "observation_id": obs["id"],
                    "user_id": user,
                    "attribution": p.get("attribution", ""),
                    "license": p["license_code"],
                    "common_name": (obs.get("taxon") or {}).get("preferred_common_name", ""),
                    "species": (obs.get("taxon") or {}).get("name", ""),
                    "datetime": obs.get("time_observed_at") or obs.get("observed_on") or "",
                }
            )
            if len(rows) >= quota:
                break
    return rows


def coco_elephants(zip_path: str, min_area: float) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z, z.open("annotations/instances_train2017.json") as f:
        coco = json.load(f)
    cid = next(c["id"] for c in coco["categories"] if c["name"] == "elephant")
    images = {im["id"]: im for im in coco["images"]}
    biggest: dict[int, float] = {}
    for a in coco["annotations"]:
        if a["category_id"] == cid and not a["iscrowd"]:
            im = images[a["image_id"]]
            frac = a["bbox"][2] * a["bbox"][3] / (im["width"] * im["height"])
            biggest[a["image_id"]] = max(biggest.get(a["image_id"], 0.0), frac)
    keep = sorted(i for i, f in biggest.items() if f >= min_area)
    return pd.DataFrame(
        {
            "url": [images[i]["coco_url"] for i in keep],
            "photo_id": keep,
            "user_id": [f"coco{i}" for i in keep],
            "license": [str(images[i]["license"]) for i in keep],
            "attribution": [images[i].get("flickr_url", "") for i in keep],
            "common_name": "elephant",
            "species": "",
            "datetime": "",
        }
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ccfg = cfg["data"]["clear_photos"]
    frames = []
    seen: set[int] = set()
    for item in ccfg["inat_queries"]:
        rows = query_inat(item["params"], item["quota"], ccfg["per_user"], seen)
        print(f"iNat {item['name']:22} {len(rows):5d} photos")
        df = pd.DataFrame(rows)
        df["fg_class"], df["source"] = item["class"], "iNaturalist"
        df["group"] = "inat/" + df["user_id"].astype(str)
        frames.append(df)
    coco = coco_elephants(str(resolve(cfg, ccfg["coco_annotations_zip"])), ccfg["coco_min_area"])
    coco["fg_class"], coco["source"] = "elephant", "COCO 2017"
    coco["group"] = "COCO/" + coco["photo_id"].astype(str)
    print(f"COCO elephants           {len(coco):5d} photos")
    frames.append(coco)
    index = pd.concat(frames, ignore_index=True)

    url_col = cfg["data"]["url_column"]
    index[url_col] = index["url"]
    index["image_key"] = index["url"]
    index["dataset_name"] = index["source"]
    index["image_id"] = index["photo_id"].astype(str)
    index["local_path"] = [
        f"clear/{c}/{s.split()[0].lower()}_{p}.jpg"
        for c, s, p in zip(index["fg_class"], index["source"], index["photo_id"], strict=True)
    ]
    out = download_all(index, cfg, resolve(cfg, cfg["data"]["images_dir"]))
    dest = resolve(cfg, ccfg["csv"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    ok = out["ok"].astype(bool)
    print(f"{ok.sum()} ok / {len(out)} -> {dest}")
    print(out[ok].groupby(["fg_class", "source"]).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
