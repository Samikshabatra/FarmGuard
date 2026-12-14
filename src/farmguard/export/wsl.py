"""Re-run a project script inside WSL Ubuntu (env from ``scripts/setup_wsl.sh``).

Used by INT8 export: some Windows PCs (Smart App Control / WDAC) refuse to load
``_pywrap_tensorflow_lite_calibration_wrapper.pyd``, so ``scripts/export.py`` hands itself
to WSL automatically.

The WSL env has CUDA TensorFlow, but TF 2.20 has no kernels for the RTX 5060 (Blackwell,
sm_120): every GPU op fails with CUDA_ERROR_INVALID_HANDLE. So the GPU is hidden
(``CUDA_VISIBLE_DEVICES=``) unless a caller asks for it. GPU training instead uses Keras's
PyTorch backend (PyTorch cu128 supports sm_120): ``scripts/train.py --gpu``.
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

from farmguard.config import PROJECT_ROOT

WSL_DISTRO = "Ubuntu"
WSL_PYTHON = "~/.farmguard-tf/bin/python"


def calibration_available() -> bool:
    """True if this Python can run full-integer TFLite calibration."""
    try:
        from tensorflow.lite.python.optimize import (  # noqa: F401
            _pywrap_tensorflow_lite_calibration_wrapper,
        )
    except ImportError:
        return False
    return True


def to_wsl_path(path: Path) -> str:
    """``C:\\Users\\x`` -> ``/mnt/c/Users/x``."""
    p = path.resolve()
    return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}"


def rerun_in_wsl(
    script: Path,
    args: list[str],
    reason: str = "[export] TFLite calibration blocked on Windows",
    gpu: bool = False,
    env: dict[str, str] | None = None,
) -> int:
    """Run ``script`` with ``args`` inside WSL using the project's Linux TF env.

    Args:
        script: Project script to run.
        args: Its command-line arguments.
        reason: Printed before handing over.
        gpu: Leave the NVIDIA GPU visible (only useful with ``KERAS_BACKEND=torch``).
        env: Extra environment variables, e.g. ``{"KERAS_BACKEND": "torch"}``.
    """
    extra = {**({} if gpu else {"CUDA_VISIBLE_DEVICES": ""}), **(env or {})}
    prefix = "".join(f"{k}={shlex.quote(v)} " for k, v in extra.items())
    cmd = (
        f"cd {shlex.quote(to_wsl_path(PROJECT_ROOT))} && "
        f"{prefix}PYTHONPATH=src TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1 {WSL_PYTHON} "
        f"{shlex.quote(script.resolve().relative_to(PROJECT_ROOT).as_posix())} "
        + " ".join(shlex.quote(a) for a in args)
    )
    print(f"{reason} -> running in WSL {WSL_DISTRO}")
    return subprocess.call(
        ["wsl", "-d", WSL_DISTRO, "-e", "bash", "-lc", cmd], stdout=sys.stdout, stderr=sys.stderr
    )
