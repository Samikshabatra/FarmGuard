"""Build a full-screen slideshow of validation camera-trap photos for the live phone demo.

The phone (IP Webcam) films the laptop screen; each slide change trips the motion gate, so
every slide becomes one event for the ESP32. Photos come from val (never test): from visits a
board replay handled correctly (``--replay``), or from the manifest's val split. Either way a
photo is kept only if the INT8 model alerts on it alone, so the demo shows the system working
as designed rather than its failure cases (those are in the README numbers).

Usage:
    python scripts/make_demo_slideshow.py --config configs/res112_combo.yaml
Then open runs/demo_slideshow/index.html full screen (F11). Arrow keys / space / tap step through.
The folder is self-contained; to show it on a phone held up to the laptop webcam, serve just it:
    python -m http.server 8765 --directory runs/demo_slideshow
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from farmguard.config import load_config, resolve

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>FarmGuard demo slideshow</title>
<style>
html,body{{margin:0;height:100%;background:#000;color:#888;font:14px sans-serif}}
img{{position:fixed;inset:0;width:100%;height:100%;object-fit:contain}}
#cap{{position:fixed;left:12px;bottom:8px}}
</style></head><body>
<img id="im" alt="camera-trap photo"><div id="cap"></div>
<script>
const slides = {slides};
const seconds = {seconds};
let i = 0, timer;
function show(k) {{
  i = (k + slides.length) % slides.length;
  document.getElementById("im").src = slides[i].src;
  document.getElementById("cap").textContent =
    `${{i + 1}}/${{slides.length}}  true: ${{slides[i].label}}`;
  clearTimeout(timer); timer = setTimeout(() => show(i + 1), seconds * 1000);
}}
document.addEventListener("keydown", e => {{
  if (["ArrowRight", " "].includes(e.key)) show(i + 1);
  if (e.key === "ArrowLeft") show(i - 1);
}});
document.addEventListener("click", () => show(i + 1));
show(0);
</script></body></html>
"""


def correct_events(replay: Path, levels: dict[str, int]) -> set[str]:
    """Events the board got right: threat visits alerted with the true class, calm ones silent."""
    alerts: dict[str, list[dict]] = defaultdict(list)
    truth: dict[str, str] = {}
    for line in replay.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        truth[r["event"]] = r["true"]
        if r["alert"]:
            alerts[r["event"]].append(r)
    ok = set()
    for ev, true in truth.items():
        raised = [a for a in alerts[ev] if a["level"] >= 2]
        if levels.get(true, 0) >= 2:
            ok.update([ev] if any(a["label"] == true for a in raised) else [])
        elif not raised:
            ok.add(ev)
    return ok


def single_frame_ok(rows: pd.DataFrame, images: Path, cfg: dict) -> pd.Series:
    """Each slide is one photo, so it must work alone: the INT8 model must name the true class
    with alert-level confidence (threat classes), or raise nothing (calm classes)."""
    import numpy as np
    from PIL import Image

    from farmguard.data.preprocess import to_model_input
    from farmguard.export.tflite_export import Int8Model

    names = [c["name"] for c in cfg["classes"]]
    level = {c["name"]: c["alert_level"] for c in cfg["classes"]}
    thr = {c["name"]: c["threshold"] for c in cfg["classes"]}
    model = Int8Model(resolve(cfg, cfg["export"]["tflite_path"]).read_bytes())
    size = cfg["model"]["input_size"]
    keep = []
    for rel, true in zip(rows["local_path"], rows["fg_class"], strict=True):
        with Image.open(images / Path(str(rel).replace("\\", "/"))) as im:
            p = model.predict_one(to_model_input(np.asarray(im.convert("L")), size))
        top = names[int(p.argmax())]
        conf = float(p.max())
        if level[true] >= 2:
            keep.append(top == true and conf >= thr[true])
        else:
            keep.append(level[top] < 2 or conf < thr[top])
    return pd.Series(keep, index=rows.index)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--replay",
        type=Path,
        help="events.jsonl of a board replay: pick from its correct camera-trap visits. Without "
        "it, photos come from the manifest's val split (clear photos and camera-trap frames)",
    )
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument(
        "--clear",
        action="store_true",
        help="animal slides only from clear photos (iNaturalist / COCO val), not camera traps",
    )
    ap.add_argument("--seconds", type=float, default=10.0, help="per slide (board needs ~6 s)")
    ap.add_argument("--out", type=Path, default=Path("runs/demo_slideshow"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    levels = {c["name"]: c["alert_level"] for c in cfg["classes"]}
    classes = [c["name"] for c in cfg["classes"] if c["name"] != "human"]
    if args.replay:
        events = pd.read_csv(resolve(cfg, cfg["events"]["manifest"]), dtype={"sequence_id": str})
        good = correct_events(args.replay, levels)
        first = events.sort_values("frame_num").groupby("sequence_id", sort=False).head(1)
        first = first[first["sequence_id"].isin(good)].sort_values("sequence_id")
    else:
        manifest = pd.read_csv(resolve(cfg, cfg["data"]["manifest"]))
        first = manifest[(manifest["split"] == "val") & manifest["fg_class"].isin(classes)]
        first = first[first["dataset_name"] != "webcam"].sample(frac=1.0, random_state=cfg["seed"])
        if args.clear:
            clear = first["dataset_name"].isin(["iNaturalist", "COCO 2017"])
            first = first[clear | (first["fg_class"] == "empty")]
    images = resolve(cfg, cfg["data"]["images_dir"]).resolve()
    first = first[single_frame_ok(first, images, cfg)]

    out = args.out.resolve()
    (out / "img").mkdir(parents=True, exist_ok=True)
    by_class = {c: first[first["fg_class"] == c].head(args.per_class) for c in classes}
    slides = []
    for k in range(args.per_class):  # interleave classes: elephant, boar, deer, ...
        for c in classes:
            if k < len(by_class[c]):
                path = images / Path(by_class[c]["local_path"].iloc[k].replace("\\", "/"))
                # Copied in, so the folder is self-contained and can be served on its own
                # (e.g. to a phone held up to the laptop webcam) without exposing the project.
                name = f"{len(slides):02d}_{c}.jpg"
                shutil.copyfile(path, out / "img" / name)
                slides.append({"src": f"img/{name}", "label": c})
    (out / "index.html").write_text(
        PAGE.format(slides=json.dumps(slides), seconds=args.seconds), encoding="utf-8"
    )
    counts = {c: len(v) for c, v in by_class.items()}
    print(f"Wrote {out / 'index.html'}: {len(slides)} slides {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
