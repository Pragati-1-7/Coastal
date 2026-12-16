"""Plastify Vision Agent evals.

  python evals/run_evals.py            # logic scenarios (stubbed models) + real YOLO/Qwen checks
  python evals/run_evals.py --fast     # logic scenarios only (no models, ~10 s)

Part A drives the real LangGraph agent with a scripted detector and VLM, so every branch of
the incident state machine and the guardrails is tested deterministically.
Part B runs the real YOLO weights and the local Qwen3-VL on real frames.
Writes evals/report.json and exits non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from plastify.config import Config, load_config  # noqa: E402
from plastify.graph import PlastifyAgent  # noqa: E402
from plastify.vlm import VLMAssessment  # noqa: E402

RESULTS: list[dict] = []


def check(name: str, ok: bool, detail="") -> bool:
    RESULTS.append({"name": name, "ok": bool(ok), "detail": str(detail)[:400]})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))
    return ok


# ------------------------------------------------------------------ stubs
class ScriptedDetector:
    def __init__(self):
        self.next = {"count": 0, "coverage": 0.0}

    def set(self, count: int, coverage: float):
        self.next = {"count": count, "coverage": coverage}

    def detect(self, frame):
        c = self.next["count"]
        return {"count": c, "by_class": {"Plastic": c} if c else {}, "coverage": self.next["coverage"],
                "mean_conf": 0.6 if c else 0.0, "detections": [], "annotated": frame.copy()}


class ScriptedVLM:
    def __init__(self):
        self.next: dict | Exception = {}
        self.calls = 0

    def set(self, **kw):
        base = dict(status="EMPTY", waterway_visible=True, fill_percent=0, boom_visible=True, water_flow_blocked=False,
                    dominant_waste=[], hazards=[], confidence=0.9, description="scripted frame")
        base.update(kw)
        self.next = base

    def fail(self, exc: Exception):
        self.next = exc

    def assess(self, frame, hint):
        self.calls += 1
        if isinstance(self.next, Exception):
            raise self.next
        return VLMAssessment(**self.next)

    def write_report(self, facts, language="English"):
        return f"Boom at {facts['location']} is {facts['status']}. Please send a crew."


def temp_config(tmp: Path) -> Config:
    base = load_config()
    data = copy.deepcopy(dict(base))
    data["storage"].update(db_path=str(tmp / "eval.db"), snapshots_dir=str(tmp / "snaps"),
                           uploads_dir=str(tmp / "uploads"))
    data["notify"].update(channels=["outbox"], outbox_dir=str(tmp / "outbox"))
    return Config(data, base.base)


def scene(kind: str = "normal") -> np.ndarray:
    rng = np.random.default_rng(0)
    if kind == "dark":
        return np.full((480, 640, 3), 8, np.uint8)
    if kind == "blur":
        return np.full((480, 640, 3), 128, np.uint8)
    return rng.integers(40, 220, (480, 640, 3), dtype=np.uint8)


# ------------------------------------------------------------------ Part A
def part_a():
    print("\nPart A: agent logic and guardrails (scripted detector + VLM)")
    tmp = Path(tempfile.mkdtemp(prefix="plastify_eval_"))
    try:
        cfg = temp_config(tmp)
        det, vlm = ScriptedDetector(), ScriptedVLM()
        agent = PlastifyAgent(cfg, detector=det, vlm=vlm)
        cam = cfg["cameras"][0]["id"]
        cam2 = cfg["cameras"][1]["id"]
        frame = scene()

        # 1 overflow -> new incident + notify
        det.set(30, 0.35); vlm.set(status="OVERFLOWING", fill_percent=90)
        r = agent.run(cam, frame)
        check("A1 overflow opens incident and notifies", r["status"] == "OVERFLOWING" and r["action"] == "notify"
              and r["notifications"] and r["notifications"][0]["ok"], r.get("trace"))
        inc_id = r["incident_id"]
        check("A1 report written with location", cfg.camera(cam)["name"] in (r.get("report") or ""))
        check("A1 snapshot saved", Path(r["snapshot"]).exists())

        # 2 same again -> suppressed (cooldown), same incident
        r = agent.run(cam, frame)
        check("A2 repeat alert suppressed by cooldown", r["action"] == "suppressed" and r["incident_id"] == inc_id, r["action"])

        # 3 third in a row -> escalate to escalation contact
        r = agent.run(cam, frame)
        esc = cfg["authorities"][cfg.camera(cam)["authority"]]["escalation_email"]
        check("A3 3rd consecutive overflow escalates", r["action"] == "escalate"
              and r["notifications"][0]["recipient"] == esc, r["action"])

        # 4 boom clean -> camera-verified resolve
        det.set(0, 0.0); vlm.set(status="EMPTY")
        r = agent.run(cam, frame)
        inc = next(i for i in agent.store.list_incidents() if i["id"] == inc_id)
        check("A4 clean boom closes incident (camera proof)", r["action"] == "resolve" and inc["status"] == "CLOSED"
              and inc["closed_by_observation"] == r["observation_id"], (r["action"], inc["status"]))

        # 5 wrong scene: YOLO screams, VLM says no boom -> no alert
        det.set(24, 0.07); vlm.set(status="UNCLEAR", waterway_visible=False, boom_visible=False, confidence=0.0,
                                   description="people standing in a hall, no drain")
        r = agent.run(cam2, frame)
        check("A5 wrong scene -> UNCLEAR, review, no incident", r["status"] == "UNCLEAR" and r["needs_review"]
              and r["action"] == "none" and agent.store.open_incident(cam2) is None, (r["status"], r["action"]))

        # 5b nallah full of garbage but no boom in view -> must still alert (regression)
        det.set(7, 0.05); vlm.set(status="OVERFLOWING", waterway_visible=True, boom_visible=False, fill_percent=80,
                                  description="nallah filled with trash, no boom in view")
        r = agent.run(cam2, frame)
        check("A5b garbage-filled nallah without visible boom still alerts", r["severity"] >= 3 and r["action"] == "notify",
              (r["status"], r["action"]))
        inc = agent.store.open_incident(cam2)
        agent.store.update_incident(inc["id"], status="CLOSED")

        # 6 VLM crashes -> YOLO-only fallback still raises the alarm
        det.set(30, 0.4); vlm.fail(TimeoutError("ollama timed out"))
        r = agent.run(cam2, frame)
        check("A6 VLM failure falls back to YOLO-only", r["source"] == "yolo_only" and r["status"] == "OVERFLOWING"
              and r["action"] == "notify", (r["source"], r["status"]))

        # 7 big disagreement -> VLM wins, flagged for review
        tmp_cam = cfg["cameras"][0]["id"]
        det.set(30, 0.4); vlm.set(status="LOW", fill_percent=5)
        r = agent.run(tmp_cam, frame)
        check("A7 detector/VLM disagreement flagged for review", r["needs_review"] and r["status"] == "LOW", r["status"])

        # 8 flow blocked raises severity to at least HIGH
        det.set(4, 0.05); vlm.set(status="MODERATE", fill_percent=40, water_flow_blocked=True)
        r = agent.run(tmp_cam, frame)
        check("A8 blocked water flow -> at least HIGH", r["severity"] >= 3, r["status"])

        # 9/10 quality gate: dark and blurred frames skip all models
        calls = vlm.calls
        r1 = agent.run(cam, scene("dark"))
        r2 = agent.run(cam, scene("blur"))
        check("A9 dark frame skipped before models", r1["source"] == "skipped" and "dark" in r1["reasons"][0], r1.get("reasons"))
        check("A10 blurred frame skipped before models", r2["source"] == "skipped" and "blur" in r2["reasons"][0], r2.get("reasons"))
        check("A9/10 VLM not called for skipped frames", vlm.calls == calls)

        # outbox file has the expected structure
        outs = list((tmp / "outbox").glob("*.json"))
        ok = bool(outs) and all({"to", "subject", "body"} <= set(json.loads(f.read_text(encoding="utf-8"))) for f in outs)
        check("A11 outbox notifications well-formed", ok, len(outs))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ Part R
def part_r():
    print("\nPart R: routing findings to responsible parties + dashboard task API")
    tmp = Path(tempfile.mkdtemp(prefix="plastify_eval_r_"))
    try:
        cfg = temp_config(tmp)
        det, vlm = ScriptedDetector(), ScriptedVLM()
        agent = PlastifyAgent(cfg, detector=det, vlm=vlm)
        cam, cam2 = cfg["cameras"][0]["id"], cfg["cameras"][1]["id"]
        frame = scene()
        parties = lambda r: {t["party"]: t for t in r["tasks"]}

        det.set(30, 0.35); vlm.set(status="OVERFLOWING", fill_percent=90, water_flow_blocked=True,
                                   dominant_waste=["plastic bottles", "bags"])
        r = agent.run(cam, frame); p = parties(r)
        check("R1 overflow+blocked+plastic -> boom crew, drains dept, recyclers",
              {"swm", "storm_water_drains", "recycling_partners"} <= set(p) and "pollution_board" not in p, sorted(p))
        check("R1 boom crew and drains are P1", p["swm"]["priority"] == "P1" and p["storm_water_drains"]["priority"] == "P1")
        sent = {json.loads(f.read_text(encoding="utf-8"))["to"] for f in (tmp / "outbox").glob("*.json")}
        check("R1 each party notified at its own ward contact",
              {"swm.heast@example.gov.in", "swd.mumbai@example.gov.in", "ops@plasticpay.example.org"} <= sent, sorted(sent))

        n_before = len(agent.store.list_tasks())
        r = agent.run(cam, frame)
        t = agent.store.open_task(cam, "swm", "clear_boom")
        check("R2 repeat sighting de-duplicated (no new tasks, seen 2x)",
              len(agent.store.list_tasks()) == n_before and t["seen_count"] == 2 and not any(x["new"] for x in r["tasks"]))

        det.set(1, 0.01); vlm.set(status="MODERATE", fill_percent=25, water_condition="oily_sheen",
                                  hazards=["dead_animal"], dominant_waste=["leaves"])
        r = agent.run(cam2, frame); p = parties(r)
        check("R3 oily water -> pollution board; suspected carcass -> control room to verify first",
              set(p) == {"pollution_board", "control_room"} and p["control_room"]["kind"] == "verify:sanitation", sorted(p))

        vlm.set(status="LOW", fill_percent=5, hazards=["sharp_or_medical"], dumping_on_bank=True)
        r = agent.run(cam2, frame); p = parties(r)
        check("R4 suspected syringes -> P1 verify task (not straight to health); bank dumping -> ward office",
              any(t["kind"] == "verify:biomedical" and t["priority"] == "P1" for t in r["tasks"]) and "health" not in p
              and p.get("ward_office", {}).get("kind") == "dumping_hotspot", sorted(p))

        det.set(24, 0.07); vlm.set(status="UNCLEAR", waterway_visible=False, boom_visible=False, confidence=0.0)
        r = agent.run(cam2, frame); p = parties(r)
        check("R5 wrong scene -> only a control-room review task", set(p) == {"control_room"}, sorted(p))

        det.set(0, 0.0); vlm.set(status="EMPTY")
        agent.run(cam, frame)
        st = {(t["party"], t["kind"]): t["status"] for t in agent.store.list_tasks() if t["camera_id"] == cam}
        check("R6 clean boom auto-closes crew/drains/recycler tasks",
              st[("swm", "clear_boom")] == "DONE" and st[("storm_water_drains", "unblock_flow")] == "DONE", st)
        st2 = {t["kind"]: t["status"] for t in agent.store.list_tasks() if t["camera_id"] == cam2}
        check("R6 pollution/verification tasks stay open until a human closes them",
              st2["pollution_check"] == "OPEN" and st2["verify:sanitation"] == "OPEN", st2)

        from fastapi.testclient import TestClient
        import plastify.dashboard as dash
        dash.store, dash.cfg = agent.store, cfg
        with TestClient(dash.app) as c:
            ps = {x["id"]: x for x in c.get("/api/parties").json()}
            check("R7 dashboard lists all 7 party panels with counts", len(ps) == 7 and ps["health"]["open"] == 0
                  and ps["control_room"]["open"] == 3, {k: (v["open"], v["p1"]) for k, v in ps.items()})
            vt = next(x for x in c.get("/api/tasks?party=control_room&active=true").json() if x["kind"] == "verify:biomedical")
            fw = c.post(f"/api/tasks/{vt['id']}/forward")
            ps = {x["id"]: x for x in c.get("/api/parties").json()}
            check("R7b 'Confirm & send' forwards the job to Public Health as P1", fw.status_code == 200
                  and ps["health"]["open"] == 1 and ps["health"]["p1"] == 1
                  and c.post(f"/api/tasks/{vt['id']}/forward").status_code == 404, fw.text)
            hs = c.get("/api/tasks?party=health&active=true").json()
            check("R7 party panel only shows its own tasks", hs and all(x["party"] == "health" for x in hs))
            tid = hs[0]["id"]
            ok1 = c.post(f"/api/tasks/{tid}", json={"status": "ACK"}).status_code == 200
            ok2 = c.post(f"/api/tasks/{tid}", json={"status": "DONE", "note": "removed by crew"}).status_code == 200
            done = next(x for x in c.get("/api/tasks?party=health").json() if x["id"] == tid)
            check("R8 acknowledge then mark done with a note", ok1 and ok2 and done["status"] == "DONE"
                  and done["note"] == "removed by crew", done["status"])
            check("R8 invalid status rejected, unknown party 404",
                  c.post(f"/api/tasks/{tid}", json={"status": "DELETE"}).status_code == 400
                  and c.get("/api/tasks?party=nobody").status_code == 404)
            page = c.get("/").text
            check("R9 control room page has party panels", "Who needs to act" in page and "/api/parties" in page)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ Part B
def part_b():
    print("\nPart B: real YOLO + Qwen3-VL")
    from plastify.camera import blur_faces, sample_video
    from plastify.detector import TrashDetector
    from plastify.vlm import QwenVLM

    base = load_config()
    m = base["models"]
    nallah_path = ROOT / "samples" / "commons" / "Oshiwara_river.jpg"
    team_path = ROOT.parent / "DSC00455.JPG"  # team photo: not published, checks skipped if absent
    nallah = cv2.imread(str(nallah_path))
    team = cv2.imread(str(team_path)) if team_path.exists() else None
    check("B0 sample nallah photo readable", nallah is not None, nallah_path)

    det = TrashDetector(base.path(m["yolo_weights"]), m["yolo_conf"], m["yolo_imgsz"])
    t = time.time(); y = det.detect(nallah); yt = time.time() - t
    check("B1 YOLO loads best.pt and finds waste in a nallah", y["count"] > 0, f"{y['count']} items in {yt:.1f}s")

    vlm = QwenVLM(m["ollama_host"], m["vlm_model"], m["vlm_timeout_s"], m["vlm_max_side"])
    t = time.time()
    try:
        a = vlm.assess(nallah, y)
        vt = time.time() - t
        check("B3 Qwen3-VL returns schema-valid JSON", True, f"{vt:.0f}s")
        check("B3b Qwen3-VL answers fast (no hidden thinking)", vt < 120, f"{vt:.0f}s")
        check("B3c Qwen3-VL sees the waterway and its waste", a.waterway_visible and a.status in ("MODERATE", "HIGH", "OVERFLOWING"),
              a.model_dump())
    except Exception as e:
        check("B3 Qwen3-VL returns schema-valid JSON", False, f"{type(e).__name__}: {e}")

    tmp = Path(tempfile.mkdtemp(prefix="plastify_eval_b_"))
    try:
        cfg = temp_config(tmp)
        agent = PlastifyAgent(cfg, detector=det, vlm=vlm)
        if team is None:
            print("  (team photo not present: skipping face-blur and wrong-scene checks B2/B4/B5)")
        else:
            from plastify.camera import _face_boxes
            faces = _face_boxes(team)
            blurred = blur_faces(team)
            changed = faces and float(np.abs(blurred.astype(int) - team.astype(int)).mean()) > 0
            check("B2 faces detected and blurred", bool(changed), f"{len(faces)} faces")
            a = vlm.assess(blurred, det.detect(team))
            check("B4 Qwen3-VL recognises wrong scene (team photo)", not a.waterway_visible or a.status == "UNCLEAR",
                  a.model_dump())
            t = time.time(); r = agent.run(cfg["cameras"][0]["id"], team); et = time.time() - t
            check("B5 full graph on team photo: no false alert", r["status"] == "UNCLEAR" and r["action"] == "none",
                  f"{r['status']} / {r['action']} in {et:.0f}s; trace {r['trace']}")

        t = time.time()
        rep = vlm.write_report({"camera": "CAM-X", "location": "Mithi river boom, Kurla", "ward": "H-East",
                                "status": "OVERFLOWING", "action": "notify",
                                "evidence": ["YOLO: 31 items", "VLM: OVERFLOWING ~90% full"]})
        check("B6 Qwen writes a clean incident report", len(rep) > 40 and "<think>" not in rep and "Mithi" in rep,
              f"{time.time() - t:.0f}s: {rep[:160]}")

        # video: build a 4 s clip and sample 3 frames from it
        vid = tmp / "clip.mp4"
        small = cv2.resize(nallah, (640, 427))
        w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 427))
        for _ in range(40):
            w.write(small)
        w.release()
        frames = sample_video(vid, 3)
        check("B7 video sampling returns N evenly spaced frames", len(frames) == 3, [t for t, _ in frames])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    part_a()
    part_r()
    if not args.fast:
        part_b()
    passed = sum(r["ok"] for r in RESULTS)
    print(f"\n{passed}/{len(RESULTS)} checks passed in {time.time() - t0:.0f}s")
    (ROOT / "evals" / "report.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False), encoding="utf-8")
    sys.exit(0 if passed == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
