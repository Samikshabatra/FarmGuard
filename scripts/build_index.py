"""Step 1: download LILA's master image index (~870 MB zip) and build a balanced FarmGuard index.

Usage:
    python scripts/build_index.py --config configs/baseline.yaml [--download]
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from tqdm import tqdm

from farmguard.config import load_config, resolve
from farmguard.data.lila_index import build_index

CHUNKS = 16  # parallel ranged connections: one LILA connection is often ~0.2 MB/s


def _fetch_range(url: str, part: Path, lo: int, hi: int, bar: tqdm) -> None:
    """Download bytes [lo, hi] into ``part``, resuming whatever is already there."""
    for _attempt in range(6):
        have = part.stat().st_size if part.exists() else 0
        if lo + have > hi:
            return
        try:
            headers = {"Range": f"bytes={lo + have}-{hi}"}
            with requests.get(url, stream=True, timeout=60, headers=headers) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"server ignored Range request (HTTP {r.status_code})")
                with part.open("ab") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
                        bar.update(len(block))
        except requests.RequestException as exc:
            tqdm.write(f"{part.name}: {exc}; retrying")
    if part.stat().st_size != hi - lo + 1:
        raise RuntimeError(f"{part.name} incomplete after retries")


def download(url: str, dest: Path, chunks: int = CHUNKS) -> None:
    """Fetch ``url`` to ``dest`` over ``chunks`` parallel resumable range requests."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = int(requests.head(url, timeout=60, allow_redirects=True).headers["Content-Length"])
    step = -(-total // chunks)
    spans = [(i * step, min(total, (i + 1) * step) - 1) for i in range(chunks)]
    parts = [dest.with_name(f"{dest.name}.part{i:02d}") for i in range(chunks)]
    done = sum(p.stat().st_size for p in parts if p.exists())
    with (
        tqdm(total=total, initial=done, unit="B", unit_scale=True, desc=dest.name) as bar,
        ThreadPoolExecutor(max_workers=chunks) as pool,
    ):
        futures = [
            pool.submit(_fetch_range, url, part, lo, hi, bar)
            for part, (lo, hi) in zip(parts, spans, strict=True)
        ]
        for fut in futures:
            fut.result()
    tmp = dest.with_name(dest.name + ".joining")
    with tmp.open("wb") as out:
        for part in parts:
            out.write(part.read_bytes())
    if tmp.stat().st_size != total:
        raise RuntimeError(f"joined size {tmp.stat().st_size} != {total}")
    if not zipfile.is_zipfile(tmp):
        raise RuntimeError("joined file is not a valid zip")
    tmp.replace(dest)
    for part in parts:
        part.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--download", action="store_true", help="fetch the LILA index zip if missing")
    args = ap.parse_args()
    cfg = load_config(args.config)

    url = cfg["data"]["lila_index_url"]
    zip_path = resolve(cfg, cfg["data"]["raw_dir"]) / Path(url).name
    if not zip_path.exists():
        if not args.download:
            print(f"Missing {zip_path}. Re-run with --download to fetch it from {url}")
            return 1
        download(url, zip_path)

    index = build_index(zip_path, cfg)
    out = resolve(cfg, cfg["data"]["index_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(out, index=False)
    print(f"Wrote {len(index)} rows -> {out}")
    print(index["fg_class"].value_counts().to_string())
    print("\nTop datasets per class:")
    top = index.groupby("fg_class")["dataset_name"].agg(
        lambda s: s.value_counts().head(3).to_dict()
    )
    print(top.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
