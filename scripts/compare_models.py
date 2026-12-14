"""Compare INT8 models with different class lists on the same images (FarmGuard 4-class work).

Sets (val only, never test):
  clear   - val split of the clear-photo manifest (iNaturalist/COCO animals, people, empty)
  camtrap - real LILA camera-trap val frames (elephant, deer, empty), split into day and night
  live    - frames from a live webcam demo run, hand-labelled per event (``--live-labels``)

Each model's output is mapped onto the 4 names elephant / deer / human / empty; any other
class it predicts (boar, monkey, other animal) counts as wrong.

Usage:
    python scripts/compare_models.py
        --models models/farmguard112h_int8.tflite:configs/res112_human.yaml
                 models/farmguard112c_int8.tflite:configs/res112_clear.yaml
        --live-run runs/live/20261204-221239 --live-labels configs/live_labels_20261204.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from farmguard.config import load_config, resolve
from farmguard.data.preprocess import to_model_input
from farmguard.export.tflite_export import Int8Model

TO_FOUR = {"deer_antelope": "deer"}  # older models' name for deer
FOUR = ["elephant", "deer", "human", "empty"]


def predict(model: Int8Model, names: list[str], frames: list[np.ndarray]) -> list[str]:
    out = []
    for x in frames:
        p = model.predict_one(x)
        out.append(TO_FOUR.get(names[int(p.argmax())], names[int(p.argmax())]))
    return out


def load(paths: list[Path], size: int) -> list[np.ndarray]:
    return [to_model_input(np.asarray(Image.open(p).convert("L")), size) for p in paths]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="tflite:config pairs")
    ap.add_argument("--clear-manifest", default="data/processed/manifest_clear.csv")
    # Any manifest built with the shared split works: every image keeps one split everywhere.
    ap.add_argument("--camtrap-manifest", default="data/processed/manifest_combo.csv")
    ap.add_argument("--phone-val", help="csv of val-split phone composites (make_composites.py)")
    ap.add_argument("--live-run", type=Path)
    ap.add_argument("--live-labels", type=Path)
    args = ap.parse_args()

    models = []
    for spec in args.models:
        tfl, cfg_path = spec.split(":", 1)
        cfg = load_config(cfg_path)
        names = [c["name"] for c in cfg["classes"]]
        models.append((Path(tfl).stem, Int8Model(Path(tfl).read_bytes()), names, cfg))
    cfg0 = models[0][3]
    images = resolve(cfg0, cfg0["data"]["images_dir"])
    size = cfg0["model"]["input_size"]

    sets: dict[str, pd.DataFrame] = {}
    clear = pd.read_csv(args.clear_manifest)
    sets["clear val"] = clear[clear["split"] == "val"].assign(
        truth=lambda d: d["fg_class"], path=lambda d: d["local_path"]
    )
    cam = pd.read_csv(args.camtrap_manifest)
    cam = cam[cam["split"] == "val"]
    cam = cam[cam["fg_class"].isin(["elephant", "deer_antelope", "deer", "empty"])]
    cam = cam[~cam["dataset_name"].isin(["COCO 2017", "webcam", "iNaturalist", "composite"])]
    cam = cam.assign(truth=cam["fg_class"].replace(TO_FOUR), path=cam["local_path"])
    sets["camera trap, day"] = cam[~cam["is_night"].astype(bool)]
    sets["camera trap, night"] = cam[cam["is_night"].astype(bool)]

    if args.phone_val:
        phone = pd.read_csv(args.phone_val)
        sets["phone photos (synthetic)"] = phone.assign(
            truth=phone["fg_class"], path=phone["local_path"]
        )

    rows = []
    for set_name, df in sets.items():
        frames = load([images / Path(str(p).replace("\\", "/")) for p in df["path"]], size)
        truth = df["truth"].to_numpy()
        for tag, model, names, _ in models:
            pred = np.array(predict(model, names, frames))
            rec = {c: float((pred[truth == c] == c).mean()) for c in FOUR if (truth == c).any()}
            rows.append(
                {
                    "set": set_name,
                    "model": tag,
                    "n": len(df),
                    "accuracy": float((pred == truth).mean()),
                    **{f"{c} recall": v for c, v in rec.items()},
                }
            )
    if args.live_run and args.live_labels:
        labels = yaml.safe_load(args.live_labels.read_text(encoding="utf-8"))
        truth_of = {f"motion_{e}": c for c, evs in labels.items() for e in evs}
        recs = [json.loads(x) for x in (args.live_run / "events.jsonl").read_text().splitlines()]
        recs = [r for r in recs if r["event"] in truth_of and r.get("snapshot")]
        frames = load([args.live_run / "snapshots" / r["snapshot"] for r in recs], size)
        truth = np.array([truth_of[r["event"]] for r in recs])
        for tag, model, names, _ in models:
            pred = np.array(predict(model, names, frames))
            rec = {c: float((pred[truth == c] == c).mean()) for c in FOUR if (truth == c).any()}
            rows.append(
                {
                    "set": "live phone demo",
                    "model": tag,
                    "n": len(recs),
                    "accuracy": float((pred == truth).mean()),
                    **{f"{c} recall": v for c, v in rec.items()},
                }
            )
    table = pd.DataFrame(rows).round(3)
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
