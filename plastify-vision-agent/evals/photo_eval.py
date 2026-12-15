"""Real-photo eval: YOLO + Qwen3-VL through the full LangGraph on labelled Commons photos.

  python evals/photo_eval.py [--only name_substring]

Labels (samples/commons/labels.json) were set by a person looking at each photo:
  alert    -> the agent must raise HIGH/OVERFLOWING
  no_alert -> the agent must NOT raise an alert
  any      -> ambiguous scene, reported but not scored
Writes evals/photo_report.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

from plastify.graph import PlastifyAgent  # noqa: E402
from run_evals import temp_config  # noqa: E402

SAMPLES = ROOT / "samples" / "commons"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    args = ap.parse_args()
    labels = json.loads((SAMPLES / "labels.json").read_text(encoding="utf-8"))
    tmp = Path(tempfile.mkdtemp(prefix="plastify_photo_"))
    rows = []
    try:
        cfg = temp_config(tmp)
        agent = PlastifyAgent(cfg)
        cam = cfg["cameras"][0]["id"]
        for name, want in labels.items():
            if args.only and args.only not in name:
                continue
            img = cv2.imread(str(SAMPLES / name))
            t = time.time()
            r = agent.run(cam, img)
            alert = r["severity"] >= 3
            ok = None if want == "any" else (alert if want == "alert" else not alert)
            v = r.get("vlm") or {}
            rows.append({"image": name, "expected": want, "status": r["status"], "alert": alert, "ok": ok,
                         "needs_review": r.get("needs_review"), "seconds": round(time.time() - t, 1),
                         "yolo": {k: r["yolo"].get(k) for k in ("count", "coverage")} if r.get("yolo") else None,
                         "vlm": {k: v.get(k) for k in ("status", "fill_percent", "boom_visible", "confidence", "description")},
                         "reasons": r.get("reasons")})
            mark = {True: "PASS", False: "FAIL", None: " -- "}[ok]
            print(f"[{mark}] {name[:45]:45s} want={want:8s} got={r['status']:11s} "
                  f"vlm={v.get('status')}/{v.get('fill_percent')}%/boom={v.get('boom_visible')} "
                  f"yolo={r['yolo'].get('count') if r.get('yolo') else '-'} {rows[-1]['seconds']}s", flush=True)
            # each photo is a separate scene: reset the incident state between them
            inc = agent.store.open_incident(cam)
            if inc:
                agent.store.update_incident(inc["id"], status="CLOSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    scored = [r for r in rows if r["ok"] is not None]
    passed = sum(r["ok"] for r in scored)
    print(f"\n{passed}/{len(scored)} labelled photos correct "
          f"(alerts caught: {sum(r['ok'] for r in scored if r['expected'] == 'alert')}/"
          f"{sum(r['expected'] == 'alert' for r in scored)}, false alarms avoided: "
          f"{sum(r['ok'] for r in scored if r['expected'] == 'no_alert')}/{sum(r['expected'] == 'no_alert' for r in scored)})")
    (ROOT / "evals" / "photo_report.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    sys.exit(0 if passed == len(scored) else 1)


if __name__ == "__main__":
    main()
