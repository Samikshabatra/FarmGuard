#!/usr/bin/env bash
# One-time: create the Linux TensorFlow env used ONLY for INT8 quantization (scripts/export.py).
# Why: on this Windows PC, Application Control blocks TFLite's calibration DLL, so the
# Windows export hands the quantization step to WSL automatically.
#
# Needs `uv` on the WSL PATH (or at ~/.local/bin/uv). Run from Windows:
#   wsl -d Ubuntu -e bash scripts/setup_wsl.sh
#
# GPU note (2026-12-04): installing "tensorflow[and-cuda]==2.20.0" here does see the RTX 5060,
# but TF 2.20 has no Blackwell (sm_120) kernels, so every GPU op fails with
# CUDA_ERROR_INVALID_HANDLE. tensorflow-cpu is enough; src/farmguard/export/wsl.py hides the GPU.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
VENV="$HOME/.farmguard-tf"
uv venv "$VENV" --python python3 --allow-existing
uv pip install --python "$VENV/bin/python" \
  "tensorflow-cpu==2.20.0" "keras==3.15.1" "numpy==2.4.6" "pandas>=2.2,<2.3" \
  pillow pyyaml tqdm requests
"$VENV/bin/python" -c "import tensorflow as tf; from tensorflow.lite.python.optimize import _pywrap_tensorflow_lite_calibration_wrapper; print('WSL TF', tf.__version__, 'calibration OK')"
