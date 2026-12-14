"""Reproducibility helpers."""

from __future__ import annotations

import hashlib
import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, TensorFlow and the active Keras backend (e.g. PyTorch), and request
    deterministic TF ops.

    Args:
        seed: Global seed.
        deterministic: Turn on TF op determinism (slightly slower).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf  # local import: data scripts should not pay TF start-up cost

    tf.random.set_seed(seed)
    if deterministic:
        tf.config.experimental.enable_op_determinism()
    import keras

    keras.utils.set_random_seed(seed)  # also seeds torch when KERAS_BACKEND=torch
    if keras.backend.backend() == "torch":
        import torch

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = deterministic


def stable_fraction(key: str, salt: str = "") -> float:
    """Map a string to a stable pseudo-random number in [0, 1).

    Used for deterministic sampling that does not depend on row order.
    """
    digest = hashlib.sha1(f"{salt}|{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64
