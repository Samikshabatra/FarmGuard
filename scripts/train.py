"""Step 4: train the classifier (best checkpoint by validation metric).

Usage:
    python scripts/train.py --config configs/baseline.yaml
    python scripts/train.py --config configs/baseline.yaml --gpu   # NVIDIA GPU via WSL + PyTorch

``--gpu``: Windows TensorFlow cannot use a GPU, and TF 2.20 has no kernels for the RTX 5060
(Blackwell). So this re-runs inside WSL with ``KERAS_BACKEND=torch`` (PyTorch cu128). The saved
``.keras`` checkpoint is backend-independent; export still runs on TensorFlow.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from farmguard.config import PROJECT_ROOT, load_config
from farmguard.export.wsl import rerun_in_wsl
from farmguard.training.trainer import train
from farmguard.utils.seed import set_seed
from farmguard.utils.tracking import Run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpu", action="store_true", help="train on the NVIDIA GPU (WSL + PyTorch)")
    args = ap.parse_args()
    if args.gpu and sys.platform == "win32":
        config_rel = Path(args.config).resolve().relative_to(PROJECT_ROOT).as_posix()
        return rerun_in_wsl(
            Path(__file__),
            ["--config", config_rel, "--gpu"],
            reason="[train] GPU training",
            gpu=True,
            env={"KERAS_BACKEND": "torch"},
        )
    if args.gpu:
        import tensorflow as tf
        import torch

        tf.config.set_visible_devices([], "GPU")  # tf.data stays on CPU; TF has no sm_120 kernels

        if os.environ.get("KERAS_BACKEND") != "torch" or not torch.cuda.is_available():
            print("ERROR: --gpu needs KERAS_BACKEND=torch and a CUDA-capable PyTorch")
            return 1
        print(f"[train] Keras backend torch on {torch.cuda.get_device_name(0)}")
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    run = Run(cfg, "train")
    model = train(cfg, run)
    run.finish()
    print(f"\nBest model: {run.metrics['best_checkpoint']}  ({model.count_params():,} params)")
    print(f"Run folder: {run.dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
