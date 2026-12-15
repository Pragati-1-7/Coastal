"""Plastify Vision Agent CLI.

  python main.py once                      # sample every camera once
  python main.py once --camera CAM-MITHI-01 --image some.jpg
  python main.py run                       # scheduler: each camera every interval_seconds
  python main.py dashboard                 # control room at http://localhost:8100
  python main.py once --no-vlm             # YOLO-only fallback mode
  python main.py once --camera CAM-MITHI-01 --video clip.mp4 --frames 3
"""
from __future__ import annotations

import argparse
import json
import random
import signal
import sys
import time

import cv2

from plastify.config import load_config


def build_agent(cfg, use_vlm: bool):
    from plastify.graph import PlastifyAgent
    return PlastifyAgent(cfg, vlm=None if use_vlm else False)


def print_result(out: dict):
    keep = {k: out.get(k) for k in ("camera_id", "status", "severity", "source", "needs_review", "reasons",
                                     "action", "incident_id", "snapshot", "trace")}
    print(json.dumps(keep, indent=2, ensure_ascii=False))


def cmd_once(cfg, args):
    agent = build_agent(cfg, not args.no_vlm)
    cams = [args.camera] if args.camera else [c["id"] for c in cfg["cameras"]]
    if args.video:
        from plastify.camera import sample_video
        frames = sample_video(args.video, args.frames)
        if not frames:
            sys.exit(f"Cannot read frames from {args.video}")
        for t, frame in frames:
            print(f"--- video t={t}s ---")
            print_result(agent.run(cams[0], frame))
        return
    for cid in cams:
        frame = cv2.imread(args.image) if args.image else None
        if args.image and frame is None:
            sys.exit(f"Cannot read {args.image}")
        print_result(agent.run(cid, frame))


def cmd_run(cfg, args):
    agent = build_agent(cfg, not args.no_vlm)
    smp = cfg["sampling"]
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    # stagger first runs so cameras don't hit the CPU at the same time
    next_due = {c["id"]: time.time() + i * 20 for i, c in enumerate(cfg["cameras"])}
    last_purge = 0.0
    print(f"Scheduler started: {len(next_due)} cameras, every {smp['interval_seconds']} s. Ctrl+C to stop.")
    while not stop["flag"]:
        now = time.time()
        for cid, due in next_due.items():
            if now >= due and not stop["flag"]:
                try:
                    print_result(agent.run(cid))
                except Exception as e:  # one broken camera must not stop the others
                    print(f"[{cid}] failed: {type(e).__name__}: {e}", file=sys.stderr)
                next_due[cid] = time.time() + smp["interval_seconds"] + random.uniform(0, smp["jitter_seconds"])
        if now - last_purge > 86400:
            n = agent.store.purge_old_snapshots(agent.snap_dir, cfg["storage"]["keep_snapshots_days"])
            last_purge = now
            if n:
                print(f"Purged {n} old snapshots")
        time.sleep(2)


def cmd_dashboard(cfg, args):
    import uvicorn
    uvicorn.run("plastify.dashboard:app", host=args.host, port=args.port)


def main():
    ap = argparse.ArgumentParser(description="Plastify Vision Agent")
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("once")
    p.add_argument("--camera")
    p.add_argument("--image")
    p.add_argument("--video", help="sample frames from a video file")
    p.add_argument("--frames", type=int, default=3, help="frames to sample from --video")
    p.add_argument("--no-vlm", action="store_true")
    p = sub.add_parser("run")
    p.add_argument("--no-vlm", action="store_true")
    p = sub.add_parser("dashboard")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8100)
    args = ap.parse_args()
    cfg = load_config(args.config)
    {"once": cmd_once, "run": cmd_run, "dashboard": cmd_dashboard}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
