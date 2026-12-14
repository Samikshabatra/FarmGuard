"""Download indexed LILA images, store them as small grayscale JPEGs, discard the originals.

A camera-trap JPEG is ~0.5-3 MB; the cached 256x192 grayscale copy is ~10 KB, so 30k images fit
in a few hundred MB. Downloads are resumable: existing files are skipped.
"""

from __future__ import annotations

import hashlib
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

from farmguard.data.preprocess import is_grayscale, to_stored

JPEG_QUALITY = 90
TIMEOUT_S = 30


def local_name(image_key: str) -> str:
    """Stable file name for an image URL."""
    return hashlib.sha1(image_key.encode()).hexdigest()[:20] + ".jpg"


def _session(workers: int) -> requests.Session:
    s = requests.Session()
    retry = Retry(total=4, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry, pool_maxsize=workers)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers["User-Agent"] = "farmguard-dataset-builder/0.1"
    return s


def fetch_one(
    session: requests.Session, url: str, dest: Path, size: tuple[int, int]
) -> dict[str, Any]:
    """Download one image to ``dest`` (grayscale, resized). Returns status + night proxy."""
    if dest.exists():
        return {"ok": True, "is_gray": None, "cached": True}
    try:
        r = session.get(url, timeout=TIMEOUT_S)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content))
        img.load()
        gray = is_grayscale(img)
        dest.parent.mkdir(parents=True, exist_ok=True)
        to_stored(img, size).save(dest, "JPEG", quality=JPEG_QUALITY)
        return {"ok": True, "is_gray": gray, "cached": False}
    except Exception as exc:  # noqa: BLE001 - one bad image must not stop the batch
        return {"ok": False, "is_gray": None, "error": f"{type(exc).__name__}: {exc}"[:200]}


def download_all(
    index: pd.DataFrame,
    cfg: dict[str, Any],
    images_dir: Path,
    previous: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Download every row of ``index``; return it with ``local_path``, ``is_gray``, ``ok``.

    ``previous`` is an earlier ``downloaded.csv``. The cached copy is already grayscale, so the
    IR night proxy of a cached image can only come from the run that first downloaded it.
    """
    url_col = cfg["data"]["url_column"]
    size = tuple(cfg["data"]["stored_size"])
    workers = int(cfg["data"]["download_workers"])
    session = _session(workers)
    index = index.copy()
    if "local_path" not in index:  # event frames arrive with their own path (events/...)
        index["local_path"] = [
            str(Path(cls) / local_name(key))
            for cls, key in zip(index["fg_class"], index["image_key"], strict=True)
        ]
    results: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(fetch_one, session, row[url_col], images_dir / row["local_path"], size): i
            for i, row in index.iterrows()
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="downloading"):
            results[futures[fut]] = fut.result()
    res = pd.DataFrame.from_dict(results, orient="index")
    out = index.join(res)
    # Cached files: take the night proxy from the run that downloaded them (unknown otherwise).
    if previous is not None and "is_gray" in previous:
        known = previous.dropna(subset=["is_gray"]).drop_duplicates("image_key")
        prev_gray = known.set_index("image_key")["is_gray"]
        need = out["is_gray"].isna()
        out.loc[need, "is_gray"] = out.loc[need, "image_key"].map(prev_gray)
    return out
