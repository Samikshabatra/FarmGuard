"""FarmGuard simulator: the laptop plays camera + PIR; inference runs on the laptop or the ESP32.

Without --config it uses configs/current.yaml, the model in use. scripts/start_demo.py starts
the whole live demo (this + dashboard + slideshow) in one go.

Examples:
    # Laptop only, replay held-out night sequences (benchmark: no cooldowns)
    python scripts/simulate.py --backend local --source replay

    # Hardware-in-the-loop: ESP32 on COM5 runs the model and decides
    python scripts/simulate.py --backend serial --port COM5

    # Live demo: phone camera (IP Webcam app) -> laptop -> ESP32 -> Telegram on your phone
    python scripts/simulate.py --backend serial --port COM5 \
        --source camera --camera http://192.168.1.5:8080/video --live

    # Touch the jumper wire on GPIO4 to trigger a capture (PIR stand-in on the board)
    python scripts/simulate.py ... --backend serial --port COM5 --trigger board
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter

import pandas as pd

from farmguard.config import PROJECT_ROOT, load_config, resolve
from farmguard.data.preprocess import to_model_input
from farmguard.edge.alerts import LEVEL_TEXT, EventLog, Siren, TelegramNotifier
from farmguard.edge.backends import Backend, LocalBackend, SerialBackend, board_model_problem
from farmguard.edge.liveview import LiveView
from farmguard.edge.scoring import EventScore
from farmguard.edge.sources import CameraSource, Event, ReplaySource, center_crop


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "current.yaml"),
        help="default: configs/current.yaml, the model in use",
    )
    ap.add_argument(
        "--allow-other-model",
        action="store_true",
        help="serial backend: run even if the board holds a different model than the config",
    )
    ap.add_argument("--backend", choices=["local", "serial"], default="local")
    ap.add_argument("--port", help="ESP32 serial port, e.g. COM5")
    ap.add_argument("--source", choices=["replay", "camera"], default="replay")
    ap.add_argument("--split", default="test", help="replay split (val while tuning)")
    ap.add_argument("--night-only", action="store_true")
    ap.add_argument("--events", type=int, default=50, help="max events (0 = all)")
    ap.add_argument("--camera", default="0", help="webcam index or IP Webcam URL")
    ap.add_argument(
        "--trigger",
        choices=["auto", "board"],
        default="auto",
        help="board = wait for the ESP32 touch pin before each capture",
    )
    ap.add_argument(
        "--live",
        action="store_true",
        help="real cooldowns + Telegram + siren (default for replay is bench mode)",
    )
    ap.add_argument(
        "--event-set",
        action="store_true",
        help="replay whole bursts from scripts/build_events.py instead of the manifest split",
    )
    ap.add_argument("--quiet", action="store_true", help="no per-frame lines")
    ap.add_argument(
        "--no-siren",
        action="store_true",
        help="silence the laptop siren (on by default for --live and the camera source)",
    )
    ap.add_argument(
        "--view-port",
        type=int,
        default=8766,
        help="camera source: smooth live video at http://localhost:PORT (0 = off)",
    )
    ap.add_argument("--frame-delay", type=float, default=0.0, help="pause between frames (s)")
    ap.add_argument(
        "--roi",
        type=float,
        default=1.0,
        help="camera source: the model sees only this centred fraction of the frame "
        "(e.g. 0.6); the live view draws it as a guide box",
    )
    return ap.parse_args()


def make_backend(args: argparse.Namespace, cfg: dict) -> Backend:
    if args.backend == "serial":
        if not args.port:
            sys.exit("--port is required with --backend serial (see Device Manager > Ports)")
        b = SerialBackend(args.port, cfg["edge"]["serial_baud"])
        print(f"ESP32 ready: {b.ready}")
        problem = board_model_problem(
            b.ready, resolve(cfg, cfg["export"]["tflite_path"]).read_bytes()
        )
        if problem and not args.allow_other_model:
            b.close()
            sys.exit(f"Wrong model on the board: {problem}. Flash firmware/farmguard_esp32.")
        return b
    return LocalBackend(resolve(cfg, cfg["export"]["tflite_path"]), cfg)


def wait_for_touch(backend: Backend) -> None:
    print("Waiting for touch on GPIO4 (PIR stand-in)... Ctrl+C to stop")
    while True:
        if any(m.get("t") == "touch" for m in backend.poll()):
            return
        time.sleep(0.05)


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    size = cfg["model"]["input_size"]
    levels = {c["name"]: c["alert_level"] for c in cfg["classes"]}
    bench = not args.live
    siren_on = (args.live or args.source == "camera") and not args.no_siren
    siren = Siren(cfg["edge"]["siren_seconds"]) if siren_on else None

    stamp = time.strftime("%Y%m%d-%H%M%S")
    live_root = resolve(cfg, cfg["tracking"]["runs_dir"]) / "live"
    log = EventLog(live_root / stamp)
    live_root.mkdir(parents=True, exist_ok=True)
    (live_root / "CURRENT").write_text(stamp, encoding="utf-8")
    telegram = TelegramNotifier.from_env() if args.live else None
    if args.live and telegram is None:
        print("Telegram off (set FARMGUARD_TG_TOKEN and FARMGUARD_TG_CHAT to enable)")

    backend = make_backend(args, cfg)
    camera: CameraSource | None = None
    view: LiveView | None = None
    if args.source == "replay":
        path = cfg["events"]["manifest"] if args.event_set else cfg["data"]["manifest"]
        manifest = pd.read_csv(resolve(cfg, path), dtype={"sequence_id": str})
        source = ReplaySource(
            manifest,
            resolve(cfg, cfg["data"]["images_dir"]),
            "event" if args.event_set else args.split,
            args.night_only,
            args.events,
            cfg["edge"]["vote_window"],
            cfg["seed"],
        )
        events = iter(source)
    else:
        cam = int(args.camera) if args.camera.isdigit() else args.camera
        view = LiveView(args.view_port, roi=args.roi) if args.view_port else None
        camera = CameraSource(
            cam,
            burst=cfg["edge"]["vote_window"],
            burst_interval_s=cfg["edge"]["camera_burst_interval_s"],
            rearm_s=cfg["edge"]["camera_rearm_s"],
            max_events=args.events,
            preview=log.dir / "latest.jpg",
            on_frame=view.push if view else None,
            still_s=cfg["edge"]["camera_still_s"],
            settle_max_s=cfg["edge"]["camera_settle_max_s"],
            on_status=view.set_status if view else None,
        )
        if view:
            view.on_silence = siren.stop if siren else None
            print(f"Live video: {view.url}")
        events = iter(camera)

    session = {"model": cfg["experiment"], "backend": args.backend, "size": size}
    session["view_url"] = view.url if view else None
    (log.dir / "session.json").write_text(json.dumps(session), encoding="utf-8")
    print(f"Model: {cfg['experiment']} on {'ESP32' if args.backend == 'serial' else 'laptop'}")

    stats: Counter[str] = Counter()
    score = EventScore(levels)
    latencies: list[float] = []
    print(f"Dashboard log: {log.dir}   mode={'LIVE' if args.live else 'bench'}")
    try:
        while True:
            if args.trigger == "board":
                wait_for_touch(backend)
                event = (
                    Event(f"touch_{stats['events'] + 1}", camera.capture_burst())
                    if camera
                    else next(events, None)
                )
            else:
                event = next(events, None)
            if event is None:
                break
            stats["events"] += 1
            alerts = []
            for i, frame in enumerate(event.frames):
                if camera:
                    frame = center_crop(frame, args.roi)
                x = to_model_input(frame, size)
                if view:
                    n = len(event.frames)
                    view.set_status(f"{args.backend}: thinking on frame {i + 1}/{n}")
                r = backend.process(x, new_event=(i == 0), bench=bench)
                if view:
                    view.set_status(
                        f"{args.backend}: {r['label']} p={r['p']:.2f} votes={r['votes']} "
                        f"{r['us'] / 1000:.0f} ms"
                    )
                    if r["alert"]:
                        view.set_alert(f"ALERT {LEVEL_TEXT[r['level']]}: {r['label']}", r["level"])
                latencies.append(r["us"] / 1000)
                flag = f"  << ALERT {LEVEL_TEXT[r['level']]}" if r["alert"] else ""
                if not args.quiet or r["alert"]:
                    print(
                        f"[{event.event_id[:28]:28}] f{i} {r['label']:13} p={r['p']:.2f} "
                        f"votes={r['votes']} {r['us'] / 1000:7.1f} ms{flag}"
                    )
                rec = {"event": event.event_id, "frame": i, "true": event.true_label, **r}
                log.write(rec, frame if r["alert"] or i == len(event.frames) - 1 else None)
                if r["alert"]:
                    alerts.append(r)
                    if siren and siren.play(r["level"]):
                        print(f"   siren: {LEVEL_TEXT[r['level']]} ({r['label']})")
                    if args.live and telegram and r["level"] >= 2:
                        ok = telegram.send_photo(
                            f"FarmGuard {LEVEL_TEXT[r['level']]}: {r['label']} "
                            f"(p={r['p']:.2f}) at {time.strftime('%H:%M:%S')}",
                            frame,
                        )
                        print(f"   telegram photo {'sent' if ok else 'FAILED'}")
                if args.frame_delay:
                    time.sleep(args.frame_delay)
            # Event-level scoring (replay only: we know the truth).
            if event.true_label is not None:
                score.add(event.true_label, event.is_night, alerts)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        backend.close()
        if camera:
            camera.close()
        if view:
            view.close()

    print("\n=== summary ===")
    print(
        f"events: {stats['events']}  mean latency: "
        f"{sum(latencies) / max(len(latencies), 1):.1f} ms/frame ({args.backend})"
    )
    if score.n:
        summary = score.summary()
        summary["mean_latency_ms"] = round(sum(latencies) / max(len(latencies), 1), 3)
        summary["backend"] = args.backend
        (log.dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
