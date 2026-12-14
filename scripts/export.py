"""Step 5: INT8 quantize the best model, compare float vs INT8 on val, write model_data.h.

Usage:
    python scripts/export.py --config configs/baseline.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import keras
import numpy as np

from farmguard.config import PROJECT_ROOT, load_config, resolve
from farmguard.data.dataset import load_arrays
from farmguard.data.preprocess import normalize
from farmguard.export.c_header import render_header
from farmguard.export.tflite_export import FIRMWARE_OPS, Int8Model, convert_int8, ops_used
from farmguard.export.wsl import calibration_available, rerun_in_wsl
from farmguard.training.metrics import summarize
from farmguard.training.trainer import best_model_path
from farmguard.utils.seed import set_seed
from farmguard.utils.tracking import Run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    if sys.platform == "win32" and not calibration_available():
        config_rel = Path(args.config).resolve().relative_to(PROJECT_ROOT).as_posix()
        return rerun_in_wsl(Path(__file__), ["--config", config_rel])
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    run = Run(cfg, "export")
    ecfg = cfg["export"]

    data = load_arrays(resolve(cfg, cfg["data"]["arrays"]))
    model = keras.models.load_model(best_model_path(cfg))

    rng = np.random.default_rng(cfg["seed"])
    n_rep = min(ecfg["representative_samples"], len(data["x_train"]))
    rep = data["x_train"][rng.choice(len(data["x_train"]), n_rep, replace=False)]
    tflite_bytes = convert_int8(model, rep)

    ops = ops_used(tflite_bytes)
    unsupported = sorted(set(ops) - FIRMWARE_OPS)
    if unsupported:
        print(f"ERROR: model uses ops the firmware does not register: {unsupported}")
        return 1

    size_kb = len(tflite_bytes) / 1024
    tflite_path = resolve(cfg, ecfg["tflite_path"])
    tflite_path.parent.mkdir(parents=True, exist_ok=True)
    tflite_path.write_bytes(tflite_bytes)

    # Float vs INT8 on validation: quantization must not cost meaningful recall.
    x, y, night = data["x_val"], data["y_val"], data["night_val"]
    p_float = model.predict(normalize(x)[..., None], verbose=0)
    p_int8 = Int8Model(tflite_bytes).predict(x)
    s_float = summarize(p_float, y, night, cfg["classes"])
    s_int8 = summarize(p_int8, y, night, cfg["classes"])
    agreement = float((p_float.argmax(1) == p_int8.argmax(1)).mean())

    meta = (
        f"experiment={cfg['experiment']} commit={run.meta['git_commit']} "
        f"val_macro_recall_int8={s_int8['macro_recall']:.3f} size={size_kb:.1f}KB"
    )
    header = resolve(cfg, ecfg["header_path"])
    header.parent.mkdir(parents=True, exist_ok=True)
    header.write_text(render_header(tflite_bytes, cfg, ops, meta), encoding="utf-8")

    run.log(
        {
            "tflite_kb": size_kb,
            "ops": ops,
            "float_val": {k: v for k, v in s_float.items() if k != "confusion"},
            "int8_val": {k: v for k, v in s_int8.items() if k != "confusion"},
            "float_int8_agreement": agreement,
        }
    )
    run.finish()

    print(f"INT8 model: {tflite_path} ({size_kb:.1f} KB)  ops: {', '.join(ops)}")
    print(f"Header:     {header}")
    print(f"{'':22}{'float':>8}{'int8':>8}")
    for key in ("accuracy", "macro_recall", "elephant_recall", "false_alarm_rate"):
        print(f"{key:22}{s_float.get(key, float('nan')):8.3f}{s_int8.get(key, float('nan')):8.3f}")
    print(f"float/int8 top-1 agreement: {agreement:.3f}")
    if size_kb > ecfg["max_model_kb"]:
        print(f"WARNING: {size_kb:.0f} KB exceeds the {ecfg['max_model_kb']} KB flash budget")
    return 0


if __name__ == "__main__":
    sys.exit(main())
