"""Step 6: evaluate the INT8 model (what the ESP32 runs) and write a report.

The test split is for the final number only. Use --split val while iterating.

Usage:
    python scripts/evaluate.py --config configs/baseline.yaml --split val
    python scripts/evaluate.py --config configs/baseline.yaml --split test --i-am-done-tuning
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from farmguard.config import class_names, load_config, resolve
from farmguard.data.dataset import load_arrays
from farmguard.export.tflite_export import Int8Model
from farmguard.training.metrics import plot_confusion, plot_examples, summarize
from farmguard.utils.tracking import Run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument(
        "--i-am-done-tuning",
        action="store_true",
        help="required for --split test: the test set is touched exactly once",
    )
    args = ap.parse_args()
    if args.split == "test" and not args.i_am_done_tuning:
        print("Refusing to touch the test split without --i-am-done-tuning.")
        return 1
    cfg = load_config(args.config)
    names = class_names(cfg)
    run = Run(cfg, f"eval_{args.split}")

    data = load_arrays(resolve(cfg, cfg["data"]["arrays"]))
    x, y, night = data[f"x_{args.split}"], data[f"y_{args.split}"], data[f"night_{args.split}"]
    model = Int8Model(resolve(cfg, cfg["export"]["tflite_path"]).read_bytes())
    probs = model.predict(x)

    s = summarize(probs, y, night, cfg["classes"])
    s_night = summarize(probs[night], y[night], night[night], cfg["classes"]) if night.any() else {}
    cm = np.array(s["confusion"])
    plot_confusion(cm, names, str(run.dir / "confusion.png"), f"INT8 - {args.split}")
    plot_examples(x, y, probs, names, str(run.dir / "examples.png"))
    run.log({"split": args.split, "all": s, "night_only": s_night})
    run.finish()

    print(json.dumps({k: v for k, v in s.items() if k != "confusion"}, indent=2))
    if s_night:
        print(
            f"Night-only: macro_recall={s_night['macro_recall']:.3f} "
            f"elephant_recall={s_night.get('elephant_recall', float('nan')):.3f}"
        )
    print(f"Report (confusion.png, examples.png, metrics.json): {run.dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
