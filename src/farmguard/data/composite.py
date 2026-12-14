"""Synthetic "photo on a phone held up to the webcam" frames for the live demo.

The only training frames from the demo webcam were people (human) and the empty room (empty),
so the model learned "this webcam" = human/empty and called every phone-held animal human.
A composite puts a training photo on a phone-like screen inside a real webcam frame (empty room
or a person), labelled with the photo's class, so the model has to look at what the screen
shows. Everything is grayscale, like the stored dataset.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


@dataclass(frozen=True)
class CompositeConfig:
    """Ranges for the random phone pose and screen look (fractions of the background)."""

    roi: float = 0.6  # the live demo crops the webcam frame to this centred box
    roi_jitter: float = 0.08  # the guide box is never hit exactly
    phone_height: tuple[float, float] = (0.90, 1.35)  # long side, fraction of the view height
    max_rotation_deg: float = 12.0
    bezel_frac: float = 0.04
    letterbox_p: float = 0.25  # photo fitted inside the screen with bars, else cropped to fill
    landscape_p: float = 0.5
    glare_p: float = 0.5
    fingers_p: float = 0.6
    blur_radius: tuple[float, float] = (0.0, 1.2)
    # For ``zoom``: share of the photo's width/height shown, < 1 = close-up of the animal.
    photo_crop: tuple[float, float] = (1.0, 1.0)


def _view(bg: Image.Image, cfg: CompositeConfig, rng: np.random.Generator) -> Image.Image:
    """Crop the background like the live ROI (with jitter) and scale back to full size."""
    w, h = bg.size
    frac = float(np.clip(cfg.roi + rng.uniform(-cfg.roi_jitter, cfg.roi_jitter), 0.3, 1.0))
    cw, ch = round(w * frac), round(h * frac)
    x = int(rng.integers(0, w - cw + 1))
    y = int(rng.integers(0, h - ch + 1))
    return bg.crop((x, y, x + cw, y + ch)).resize((w, h), Image.Resampling.BILINEAR)


def zoom(photo: Image.Image, cfg: CompositeConfig, rng: np.random.Generator) -> Image.Image:
    """Random crop of the photo, near the centre where the animal usually is."""
    frac = float(rng.uniform(*cfg.photo_crop))
    w, h = photo.size
    cw, ch = round(w * frac), round(h * frac)
    x = round((w - cw) * rng.uniform(0.25, 0.75))
    y = round((h - ch) * rng.uniform(0.1, 0.7))
    return photo.crop((x, y, x + cw, y + ch))


def _screen(
    photo: Image.Image, sw: int, sh: int, cfg: CompositeConfig, rng: np.random.Generator
) -> Image.Image:
    """The photo as a phone displays it: fitted with bars, or cropped to fill."""
    pw, ph = photo.size
    if rng.random() < cfg.letterbox_p:
        bar = int(rng.choice([0, 20, 235, 255]))
        canvas = Image.new("L", (sw, sh), bar)
        scale = min(sw / pw, sh / ph)
        fw, fh = max(1, round(pw * scale)), max(1, round(ph * scale))
        canvas.paste(
            photo.resize((fw, fh), Image.Resampling.BILINEAR), ((sw - fw) // 2, (sh - fh) // 2)
        )
        return canvas
    scale = max(sw / pw, sh / ph)
    fw, fh = max(sw, round(pw * scale)), max(sh, round(ph * scale))
    big = photo.resize((fw, fh), Image.Resampling.BILINEAR)
    x, y = (fw - sw) // 2, (fh - sh) // 2
    return big.crop((x, y, x + sw, y + sh))


def compose(
    background: Image.Image,
    photo: Image.Image,
    rng: np.random.Generator,
    cfg: CompositeConfig | None = None,
) -> Image.Image:
    """Return a grayscale frame (background size) with ``photo`` on a phone screen.

    Args:
        background: A webcam frame (any mode); its size is the output size.
        photo: The image the phone shows (its class is the composite's label).
        rng: Random generator (seeded by the caller for reproducibility).
        cfg: Pose/look ranges.
    """
    cfg = cfg or CompositeConfig()
    bg = _view(background.convert("L"), cfg, rng)
    w, h = bg.size
    long_side = h * rng.uniform(*cfg.phone_height)
    short_side = long_side * rng.uniform(0.46, 0.56)  # phone aspect ~ 9:19 .. 9:16
    landscape = rng.random() < cfg.landscape_p
    pw, ph = (long_side, short_side) if landscape else (short_side, long_side)
    pw, ph = round(pw), round(ph)
    bezel = max(2, round(min(pw, ph) * cfg.bezel_frac))

    screen = _screen(photo.convert("L"), pw - 2 * bezel, ph - 2 * bezel, cfg, rng)
    arr = np.asarray(screen, dtype=np.float32)
    # A screen filmed by a webcam: lifted blacks, lower contrast, overall brightness shift.
    contrast, lift = rng.uniform(0.65, 1.0), rng.uniform(0, 45)
    arr = arr * contrast + lift + rng.uniform(-20, 20)
    if rng.random() < cfg.glare_p:
        yy, xx = np.mgrid[0 : arr.shape[0], 0 : arr.shape[1]].astype(np.float32)
        angle = rng.uniform(0, 2 * np.pi)
        ramp = (xx * np.cos(angle) + yy * np.sin(angle)) / max(arr.shape)
        arr += rng.uniform(15, 60) * np.clip(ramp - ramp.min() - 0.3, 0, None)
    screen = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    phone = Image.new("L", (pw, ph), int(rng.integers(5, 40)))
    phone.paste(screen, (bezel, bezel))
    mask = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, pw - 1, ph - 1), radius=max(3, min(pw, ph) // 10), fill=255
    )
    angle = rng.uniform(-cfg.max_rotation_deg, cfg.max_rotation_deg)
    phone = phone.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True)
    mask = mask.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True)

    # Centre near the middle (the user aims at the guide box), allowed to run off the edge.
    cx = w / 2 + rng.uniform(-0.18, 0.18) * w
    cy = h / 2 + rng.uniform(-0.12, 0.12) * h
    pos = (round(cx - phone.width / 2), round(cy - phone.height / 2))
    out = bg.copy()
    out.paste(phone, pos, mask)

    if rng.random() < cfg.fingers_p:  # fingers wrapped round one side of the phone
        draw = ImageDraw.Draw(out)
        tone = int(rng.integers(90, 200))
        side = rng.choice([-1, 1])
        fx = cx + side * phone.width / 2
        fy = cy + rng.uniform(-0.2, 0.3) * phone.height
        fw, fh = w * rng.uniform(0.05, 0.10), h * rng.uniform(0.05, 0.08)
        for k in range(int(rng.integers(1, 5))):
            y0 = fy + k * fh * 1.05
            draw.ellipse((fx - fw, y0, fx + fw, y0 + fh), fill=tone + int(rng.integers(-15, 15)))

    radius = rng.uniform(*cfg.blur_radius)
    if radius > 0.05:
        out = out.filter(ImageFilter.GaussianBlur(radius))
    noisy = np.asarray(out, dtype=np.float32) + rng.normal(0, rng.uniform(0, 6), (h, w))
    return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))
