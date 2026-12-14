"""Image preprocessing shared by training, simulator and dataset prep (train/serve parity).

The ESP32 receives exactly what ``to_model_input`` produces: a square grayscale uint8 frame.
Full frames are squashed (not cropped) so an animal at the frame edge is never cut off.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

GRAY_TOLERANCE = 6.0  # mean |R-G|+|G-B| below this => IR / night (grayscale) frame


def to_pil(img: Image.Image | np.ndarray) -> Image.Image:
    """Accept PIL images or HxW / HxWx3 uint8 arrays (RGB order)."""
    if isinstance(img, Image.Image):
        return img
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def is_grayscale(img: Image.Image | np.ndarray) -> bool:
    """Detect IR/night frames: camera traps record those with equal R, G, B channels."""
    pil = to_pil(img)
    if pil.mode in ("L", "I", "I;16"):
        return True
    small = np.asarray(pil.convert("RGB").resize((64, 48)), dtype=np.int16)
    diff = np.abs(small[..., 0] - small[..., 1]) + np.abs(small[..., 1] - small[..., 2])
    return float(diff.mean()) < GRAY_TOLERANCE


def to_stored(img: Image.Image | np.ndarray, size: tuple[int, int]) -> Image.Image:
    """Grayscale + squash to the cached storage size (width, height)."""
    return to_pil(img).convert("L").resize(size, Image.Resampling.BILINEAR)


def to_model_input(img: Image.Image | np.ndarray, input_size: int) -> np.ndarray:
    """Return the ``(input_size, input_size)`` uint8 frame the model and ESP32 consume."""
    pil = to_pil(img).convert("L").resize((input_size, input_size), Image.Resampling.BILINEAR)
    return np.asarray(pil, dtype=np.uint8)


def normalize(x: np.ndarray) -> np.ndarray:
    """uint8 [0, 255] -> float32 [-1, 1] (MobileNet convention)."""
    return x.astype(np.float32) / 127.5 - 1.0
