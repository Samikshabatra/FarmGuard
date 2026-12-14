"""Long GPU training, optional distillation and QAT (farmguard/training/torch_trainer.py).

Usage:
    python scripts/train_torch.py --config configs/res112_long.yaml
    python scripts/train_torch.py --config configs/res112_long.yaml --check   # Keras/torch parity

Runs inside WSL (PyTorch cu128), like ``train.py --gpu``. Writes the same
``models/<experiment>_best.keras`` checkpoint, so ``export.py`` / ``evaluate.py`` work unchanged.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from farmguard.config import PROJECT_ROOT, load_config, resolve


def build_hires(cfg: dict) -> None:
    """Cache train/val frames at ``torch_train.hires_size`` (test rows are left out)."""
    import pandas as pd

    from farmguard.data.dataset import build_arrays

    out = resolve(cfg, cfg["torch_train"]["hires_arrays"])
    if out.exists():
        return
    manifest = pd.read_csv(resolve(cfg, cfg["data"]["manifest"]), low_memory=False)
    manifest = manifest[manifest["split"] != "test"]  # index kept: rows match data.arrays
    images = resolve(cfg, cfg["data"]["images_dir"])
    np.savez(out, **build_arrays(manifest, images, cfg["torch_train"]["hires_size"]))
    print(f"Wrote {out}")


def check_parity(cfg: dict) -> int:
    """Keras and torch outputs must match, both ways."""
    import torch

    from farmguard.data.dataset import load_arrays
    from farmguard.models.mobilenet import build_model
    from farmguard.models.torch_mobilenet import save_to_keras
    from farmguard.training.torch_trainer import load_torch, predict

    # Exact float32: by default the GPU rounds convolutions to ~10-bit mantissas (TF32).
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    net, km = load_torch(cfg)
    x = load_arrays(resolve(cfg, cfg["data"]["arrays"]))["x_val"][:64]
    p_torch = predict(net, x)
    inp = x[..., None].astype("float32") / 127.5 - 1
    gap = float(np.abs(p_torch - km.predict(inp, verbose=0)).max())
    with torch.no_grad():
        for p in net.parameters():
            p.mul_(1.01)
    m = cfg["model"]
    fresh, _ = build_model(p_torch.shape[1], m["input_size"], m["alpha"], m["dropout"], False)
    save_to_keras(net, fresh)
    back = float(np.abs(predict(net, x) - fresh.predict(inp, verbose=0)).max())
    print(f"max probability gap: keras->torch {gap:.2e}, torch->keras {back:.2e}")
    return 0 if max(gap, back) < 1e-3 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--check", action="store_true", help="only test Keras/torch weight transfer")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if sys.platform == "win32":
        from farmguard.export.wsl import rerun_in_wsl

        if not args.check:
            build_hires(cfg)  # reading 25k images is much faster on the Windows side
        rel = Path(args.config).resolve().relative_to(PROJECT_ROOT).as_posix()
        return rerun_in_wsl(
            Path(__file__),
            ["--config", rel, *(["--check"] if args.check else [])],
            reason="[train] GPU training",
            gpu=True,
            env={"KERAS_BACKEND": "torch"},
        )
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    if args.check:
        return check_parity(cfg)
    from farmguard.training.torch_trainer import train
    from farmguard.utils.seed import set_seed
    from farmguard.utils.tracking import Run

    set_seed(cfg["seed"])
    run = Run(cfg, "train")
    best = train(cfg, run)
    run.finish()
    print(f"Best on val: { {k: v for k, v in best.items() if k != 'confusion'} }")
    print(f"Run folder: {run.dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
