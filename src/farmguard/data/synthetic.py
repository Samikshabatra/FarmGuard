"""Synthetic night camera-trap frames for smoke tests (no LILA download needed).

Each class gets a crude silhouette (elephant = big body + trunk, boar = low small body, ...) on a
noisy IR-like background. The point is to exercise every pipeline stage, not to be realistic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

W, H = 256, 192


def _background(rng: np.random.Generator) -> Image.Image:
    base = rng.normal(70, 18, (H // 8, W // 8)).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(base).resize((W, H), Image.Resampling.BICUBIC)
    noise = rng.normal(0, 10, (H, W))
    arr = np.asarray(img, dtype=float) + noise
    # IR flash vignette: bright centre, dark corners.
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot((xx - W / 2) / W, (yy - H / 2) / H)
    arr *= 1.2 - 0.9 * r
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


def _draw(cls: str, d: ImageDraw.ImageDraw, x: float, y: float, s: float, tone: int) -> None:
    def ell(cx: float, cy: float, rx: float, ry: float) -> None:
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=tone)

    def leg(cx: float, top: float, length: float, w: float) -> None:
        d.rectangle([cx - w, top, cx + w, top + length], fill=tone)

    if cls == "elephant":
        ell(x, y, 45 * s, 30 * s)
        ell(x + 42 * s, y - 15 * s, 18 * s, 16 * s)  # head
        ell(x + 30 * s, y - 18 * s, 14 * s, 20 * s)  # ear
        d.line([x + 55 * s, y - 10 * s, x + 62 * s, y + 35 * s], fill=tone, width=int(8 * s) + 1)
        for dx in (-30, -12, 12, 28):
            leg(x + dx * s, y + 15 * s, 35 * s, 7 * s)
    elif cls == "wild_boar":
        ell(x, y + 20 * s, 26 * s, 13 * s)
        ell(x + 26 * s, y + 24 * s, 10 * s, 8 * s)
        for dx in (-16, -6, 8, 18):
            leg(x + dx * s, y + 28 * s, 10 * s, 3 * s)
    elif cls == "deer_antelope":
        ell(x, y, 25 * s, 12 * s)
        d.line([x + 20 * s, y - 5 * s, x + 32 * s, y - 32 * s], fill=tone, width=int(5 * s) + 1)
        ell(x + 34 * s, y - 34 * s, 7 * s, 5 * s)
        for dx in (-18, -10, 12, 20):
            leg(x + dx * s, y + 8 * s, 34 * s, 2 * s)
    elif cls == "primate":
        ell(x, y + 10 * s, 12 * s, 16 * s)
        ell(x, y - 12 * s, 8 * s, 8 * s)
        d.arc([x, y, x + 40 * s, y + 40 * s], 180, 360, fill=tone, width=int(3 * s) + 1)
    elif cls == "human":
        d.rectangle([x - 9 * s, y - 25 * s, x + 9 * s, y + 25 * s], fill=tone)
        ell(x, y - 35 * s, 8 * s, 9 * s)
        leg(x - 5 * s, y + 25 * s, 30 * s, 3 * s)
        leg(x + 5 * s, y + 25 * s, 30 * s, 3 * s)
    elif cls == "other_animal":
        d.rectangle([x - 30 * s, y - 12 * s, x + 30 * s, y + 12 * s], fill=tone)
        d.rectangle([x + 28 * s, y - 20 * s, x + 42 * s, y - 4 * s], fill=tone)
        for dx in (-24, -14, 14, 24):
            leg(x + dx * s, y + 10 * s, 22 * s, 3 * s)
    # "empty": draw nothing


def make_frame(cls: str, rng: np.random.Generator, x: float, y: float, s: float) -> Image.Image:
    """One synthetic frame of class ``cls`` centred near (x, y) at scale ``s``."""
    img = _background(rng)
    tone = int(rng.choice([rng.integers(15, 45), rng.integers(170, 230)]))  # dark or IR-bright
    _draw(cls, ImageDraw.Draw(img), x, y, s, tone)
    return img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 1.2))))


def generate(
    out_dir: Path,
    classes: list[str],
    sequences_per_class: int = 40,
    frames_per_sequence: int = 3,
    n_locations: int = 24,
    seed: int = 0,
) -> pd.DataFrame:
    """Write synthetic images and return a table shaped like the real ``downloaded.csv``."""
    rng = np.random.default_rng(seed)
    rows = []
    for cls in classes:
        for seq in range(sequences_per_class):
            loc = int(rng.integers(n_locations))
            x, y = rng.uniform(60, W - 60), rng.uniform(70, H - 60)
            s = rng.uniform(0.6, 1.3)
            vx = rng.uniform(-12, 12)
            seq_id = f"syn_{cls}_{seq}"
            for f in range(frames_per_sequence):
                rel = Path(cls) / f"{seq_id}_{f}.jpg"
                path = out_dir / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                make_frame(cls, rng, x + vx * f, y, s).save(path, "JPEG", quality=90)
                rows.append(
                    {
                        "image_key": f"synthetic://{rel.as_posix()}",
                        "local_path": str(rel),
                        "fg_class": cls,
                        "dataset_name": "synthetic",
                        "location_id": f"loc{loc:02d}",
                        "sequence_id": seq_id,
                        "frame_num": f,
                        "datetime": f"2026-01-{1 + seq % 28:02d} 0{1 + f}:15:00",
                        "common_name": cls,
                        "group": f"synthetic/loc{loc:02d}",
                        "ok": True,
                        "is_gray": True,
                    }
                )
    return pd.DataFrame(rows)
