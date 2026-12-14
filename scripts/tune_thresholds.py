"""Pick alert thresholds for the INT8 model on validation frames (never test).

Elephant and deer frames should alert; human and empty frames should not. For each pair of
elephant/deer thresholds this reports how many threat frames pass and how many calm frames raise
a false alarm, then prints the pair with the most detections within ``--max-false-alarms``.
Put the chosen values in the config's ``classes`` and re-run export.py.

Usage:
    python scripts/tune_thresholds.py --config configs/res112_kd.yaml
"""

from __future__ import annotations

import argparse
import itertools
import sys

import numpy as np

from farmguard.config import class_names, load_config, resolve
from farmguard.data.dataset import load_arrays
from farmguard.export.tflite_export import Int8Model

GRID = np.arange(0.35, 0.91, 0.05)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-false-alarms", type=float, nargs="+", default=[0.03, 0.05, 0.07])
    args = ap.parse_args()
    cfg = load_config(args.config)
    names = class_names(cfg)
    data = load_arrays(resolve(cfg, cfg["data"]["arrays"]))
    y = data["y_val"]
    probs = Int8Model(resolve(cfg, cfg["export"]["tflite_path"]).read_bytes()).predict(
        data["x_val"]
    )
    top, conf = probs.argmax(1), probs.max(1)
    threats = [i for i, c in enumerate(cfg["classes"]) if c["alert_level"] >= 2]
    calm = ~np.isin(y, threats)

    def score(thr: dict[int, float]) -> tuple[list[float], float]:
        alarm = np.zeros(len(y), bool)
        for i, t in thr.items():
            alarm |= (top == i) & (conf >= t)
        hits = [float(((top == i) & alarm)[y == i].mean()) for i in threats]
        return hits, float(alarm[calm].mean())

    rows = []
    for combo in itertools.product(GRID, repeat=len(threats)):
        hits, fa = score(dict(zip(threats, combo, strict=True)))
        rows.append((combo, hits, fa))
    now = {i: cfg["classes"][i]["threshold"] for i in threats}
    label = [names[i] for i in threats]
    print(f"{'':18}{'thresholds':>16}  " + "".join(f"{n:>10}" for n in label) + "  false alarms")

    def show(tag: str, combo: tuple, hits: list[float], fa: float) -> None:
        t = "/".join(f"{v:.2f}" for v in combo)
        print(f"{tag:18}{t:>16}  " + "".join(f"{h:10.3f}" for h in hits) + f"{fa:14.3f}")

    show("config now", tuple(now.values()), *score(now))
    for cap in args.max_false_alarms:
        ok = [r for r in rows if r[2] <= cap]
        if ok:
            show(f"best, FA <= {cap:.2f}", *max(ok, key=lambda r: (np.mean(r[1]), -r[2])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
