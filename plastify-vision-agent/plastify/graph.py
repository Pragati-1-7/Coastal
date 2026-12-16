"""LangGraph agent: one run = one sampled frame of one camera.

    capture -> quality_gate --(bad)--> persist -> END
                    |
                  detect (YOLO) -> assess (Qwen VLM) -> fuse -> persist -> decide -> route
                                                                                      |
                         (notify | renotify | escalate | resolve) -> report -> notify -> END
                         (none | suppressed)                      -> END

`route` splits the structured VLM facts into work orders for each responsible party
(boom crew, storm water drains, pollution board, health, ward office, recyclers, control room).
"""
from __future__ import annotations

import operator
import time
import traceback
from pathlib import Path
from typing import Annotated, Any, TypedDict

import cv2
from langgraph.graph import END, START, StateGraph

from .camera import blur_faces, grab_frame, quality
from .config import Config
from .detector import TrashDetector, annotate_status
from .notifier import Notifier
from .routing import AUTO_CLOSE_ON_CLEAR, plan_tasks
from .storage import Store, minutes_since, now_iso
from .vlm import QwenVLM

SEVERITY = {"UNCLEAR": -1, "EMPTY": 0, "LOW": 1, "MODERATE": 2, "HIGH": 3, "OVERFLOWING": 4}
STATUS_OF = {v: k for k, v in SEVERITY.items()}
COLORS = {"EMPTY": (0, 200, 0), "LOW": (0, 200, 0), "MODERATE": (0, 200, 255),
          "HIGH": (0, 128, 255), "OVERFLOWING": (0, 0, 255), "UNCLEAR": (200, 200, 200)}


class AgentState(TypedDict, total=False):
    camera_id: str
    camera: dict
    frame: Any
    ts: str
    quality: dict
    skip_reason: str | None
    yolo: dict
    vlm: dict | None
    vlm_error: str | None
    status: str
    severity: int
    source: str
    needs_review: bool
    reasons: list[str]
    snapshot: str | None
    observation_id: int
    action: str
    incident_id: int | None
    report: str
    notifications: list[dict]
    tasks: list[dict]
    trace: Annotated[list[str], operator.add]  # step log, appended by every node


class PlastifyAgent:
    def __init__(self, cfg: Config, detector: TrashDetector | None = None, vlm: QwenVLM | None = None):
        self.cfg = cfg
        m, s = cfg["models"], cfg["storage"]
        self.store = Store(cfg.path(s["db_path"]))
        self.snap_dir = cfg.path(s["snapshots_dir"])
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.detector = detector or TrashDetector(cfg.path(m["yolo_weights"]), m["yolo_conf"], m["yolo_imgsz"])
        self.vlm = vlm if vlm is not None else QwenVLM(m["ollama_host"], m["vlm_model"],
                                                        m["vlm_timeout_s"], m["vlm_max_side"])
        self.notifier = Notifier(cfg["notify"], cfg.path(cfg["notify"]["outbox_dir"]), self.store)
        self.graph = self._build()

    # ------------------------------------------------------------------ nodes
    def capture(self, st: AgentState) -> AgentState:
        cam = self.cfg.camera(st["camera_id"])
        frame = st.get("frame")
        if frame is None:
            frame = grab_frame(cam["source"], self.cfg.base)
        if self.cfg["storage"].get("blur_faces", True):
            frame = blur_faces(frame)
        return {"camera": cam, "frame": frame, "ts": now_iso(), "trace": ["capture"]}

    def quality_gate(self, st: AgentState) -> AgentState:
        q = quality(st["frame"])
        smp = self.cfg["sampling"]
        reason = None
        if q["brightness"] < smp["min_brightness"]:
            reason = f"too dark (brightness {q['brightness']:.0f})"
        elif q["sharpness"] < smp["min_sharpness"]:
            reason = f"blurred/obstructed lens (sharpness {q['sharpness']:.0f})"
        upd: AgentState = {"quality": q, "skip_reason": reason, "trace": [f"quality:{'skip' if reason else 'ok'}"]}
        if reason:
            upd.update(status="UNCLEAR", severity=-1, source="skipped", needs_review=False,
                       reasons=[reason], yolo={}, vlm=None)
        return upd

    def detect(self, st: AgentState) -> AgentState:
        y = self.detector.detect(st["frame"])
        return {"yolo": y, "trace": [f"yolo:{y['count']} items, cov {y['coverage']:.2f}"]}

    def assess(self, st: AgentState) -> AgentState:
        if not self.vlm:
            return {"vlm": None, "vlm_error": "VLM disabled", "trace": ["vlm:disabled"]}
        t = time.time()
        try:
            a = self.vlm.assess(st["frame"], st["yolo"])
            return {"vlm": a.model_dump(), "vlm_error": None,
                    "trace": [f"vlm:{a.status} ({time.time() - t:.0f}s)"]}
        except Exception as e:  # timeout, model missing, invalid JSON ...
            return {"vlm": None, "vlm_error": f"{type(e).__name__}: {e}", "trace": ["vlm:error"]}

    def _yolo_status(self, y: dict) -> str:
        d = self.cfg["decision"]
        if y["coverage"] >= d["coverage_overflow"] or y["count"] >= d["count_overflow"]:
            return "OVERFLOWING"
        if y["coverage"] >= d["coverage_high"] or y["count"] >= d["count_high"]:
            return "HIGH"
        if y["count"] == 0:
            return "EMPTY"
        if y["count"] < 3 and y["coverage"] < 0.03:
            return "LOW"
        return "MODERATE"

    def fuse(self, st: AgentState) -> AgentState:
        """Guardrail: VLM is the judge, YOLO is the cross-check. Big disagreement -> human review."""
        y, v = st["yolo"], st.get("vlm")
        ys = self._yolo_status(y)
        reasons = [f"YOLO: {y['count']} items {y['by_class']}, coverage {y['coverage']:.0%} -> {ys}"]
        needs_review = False
        # Note: the VLM's `confidence` is about the fill level, so an UNCLEAR wrong-scene frame
        # often comes back with confidence 0 - that must not let the YOLO alarm through.
        # Wrong scene = no water channel at all. A missing boom is normal (camera angle, boom
        # submerged or broken) and must not suppress an alert about a garbage-filled nallah.
        wrong_scene = v and not v.get("waterway_visible", v["boom_visible"]) and (
            v["status"] == "UNCLEAR" or v["confidence"] >= 0.5)
        if wrong_scene:
            # Wrong scene (camera moved, lens blocked, people in front...): YOLO alone is not
            # trusted, so no alert goes out; a human looks at it instead.
            reasons.append(f"VLM: no drain/canal/river water visible ({v['description'][:160]}) -> "
                           "detector result not trusted, no alert, flagged for review")
            return {"status": "UNCLEAR", "severity": -1, "source": "fused", "needs_review": True,
                    "reasons": reasons, "trace": ["fuse:UNCLEAR (review)"]}
        if v and v["status"] != "UNCLEAR":
            vs = SEVERITY[v["status"]]
            reasons.append(f"VLM: {v['status']} ~{v['fill_percent']}% of water covered, conf {v['confidence']:.2f}"
                           + (", flow blocked" if v["water_flow_blocked"] else ""))
            gap = abs(vs - SEVERITY[ys])
            if gap <= 1:
                sev = max(vs, SEVERITY[ys])  # conservative: don't miss an overflow
            else:
                sev, needs_review = vs, True
                reasons.append(f"Detector and VLM disagree by {gap} levels -> flagged for human review")
            if v["water_flow_blocked"]:
                sev = max(sev, SEVERITY["HIGH"])
            if v["confidence"] < 0.4:
                needs_review = True
            source = "fused"
        elif v and v["status"] == "UNCLEAR":
            sev, source, needs_review = SEVERITY[ys], "yolo_only", True
            reasons.append("VLM could not judge the frame; using detector only")
        else:
            sev, source = SEVERITY[ys], "yolo_only"
            reasons.append(f"VLM unavailable ({st.get('vlm_error')}); using detector only")
        status = STATUS_OF[sev]
        return {"status": status, "severity": sev, "source": source, "needs_review": needs_review,
                "reasons": reasons, "trace": [f"fuse:{status}{' (review)' if needs_review else ''}"]}

    def persist(self, st: AgentState) -> AgentState:
        cam_id, status = st["camera_id"], st["status"]
        img = st.get("yolo", {}).get("annotated")
        img = img if img is not None else st["frame"]
        img = annotate_status(img, f"{cam_id}  {status}  {st['ts'][:16]}Z", COLORS.get(status, (255, 255, 255)))
        h, w = img.shape[:2]
        if max(h, w) > 1600:  # storage: keep snapshots small
            s = 1600 / max(h, w)
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        # ns suffix: several frames of one uploaded video can share the same second
        snap = self.snap_dir / f"{cam_id}_{st['ts'][:19].replace(':', '')}_{time.time_ns() % 10**6:06d}.jpg"
        cv2.imwrite(str(snap), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yolo = {k: v for k, v in st.get("yolo", {}).items() if k != "annotated"}
        oid = self.store.add_observation(camera_id=cam_id, ts=st["ts"], status=status, severity=st["severity"],
                                         source=st["source"], yolo=yolo, vlm=st.get("vlm"),
                                         quality=st.get("quality"), snapshot=str(snap),
                                         needs_review=st.get("needs_review", False))
        return {"snapshot": str(snap), "observation_id": oid, "trace": [f"persist:obs#{oid}"]}

    def decide(self, st: AgentState) -> AgentState:
        """Incident state machine with de-duplication, cooldown and escalation."""
        d = self.cfg["decision"]
        cam_id, sev = st["camera_id"], st["severity"]
        inc = self.store.open_incident(cam_id)
        action, inc_id = "none", inc["id"] if inc else None

        if sev >= SEVERITY["HIGH"]:
            if not inc:
                inc_id = self.store.create_incident(cam_id, sev)
                action = "notify"
            else:
                self.store.update_incident(inc_id, peak_severity=max(sev, inc["peak_severity"]))
                recent = self.store.recent_observations(cam_id, d["escalate_after_consecutive"])
                streak = len(recent) == d["escalate_after_consecutive"] and all(
                    r["severity"] >= SEVERITY["HIGH"] for r in recent)
                if streak and inc["status"] != "ESCALATED":
                    action = "escalate"
                    self.store.update_incident(inc_id, status="ESCALATED")
                elif minutes_since(inc["last_notified_ts"]) >= d["renotify_cooldown_minutes"]:
                    action = "renotify"
                else:
                    action = "suppressed"
        elif 0 <= sev <= SEVERITY["LOW"] and inc:
            action = "resolve"  # camera-verified cleanup closes the ticket
            self.store.update_incident(inc_id, status="CLOSED", closed_ts=now_iso(),
                                       closed_by_observation=st["observation_id"])
        return {"action": action, "incident_id": inc_id, "trace": [f"decide:{action}"]}

    def route(self, st: AgentState) -> AgentState:
        """Create / refresh one task per responsible party; notify each party only about its own new work."""
        cam_id = st["camera_id"]
        parties = self.cfg.get("parties", {})
        out, new = [], 0
        closed = 0
        if 0 <= st["severity"] <= SEVERITY["LOW"]:  # camera sees it clean: field jobs are done
            closed = self.store.close_tasks(cam_id, AUTO_CLOSE_ON_CLEAR, f"camera verified clear (obs #{st['observation_id']})")
        verify = self.cfg.get("routing", {}).get("verify_hazards", True)
        for t in plan_tasks(st, verify_hazards=verify):
            existing = self.store.open_task(cam_id, t["party"], t["kind"])
            if existing:
                self.store.touch_task(existing["id"], evidence=t["evidence"], snapshot=st["snapshot"],
                                      priority=min(existing["priority"], t["priority"]))
                out.append({**t, "id": existing["id"], "new": False})
                continue
            tid = self.store.create_task(camera_id=cam_id, incident_id=st.get("incident_id"),
                                         observation_id=st["observation_id"], snapshot=st["snapshot"], **t)
            new += 1
            out.append({**t, "id": tid, "new": True})
            contact = self._party_contact(parties.get(t["party"], {}), st["camera"])
            if contact:
                self.notifier.send(st.get("incident_id"), {"email": contact},
                                   f"[{t['priority']}] {t['title']} (task #{tid})",
                                   f"{t['instructions']}\n\nEvidence: {t['evidence']}\nCamera {cam_id}, {st['ts']}",
                                   Path(st["snapshot"]))
        label = ",".join(sorted({t["party"] for t in out})) or "none"
        return {"tasks": out, "trace": [f"route:{label} ({new} new{f', {closed} closed' if closed else ''})"]}

    @staticmethod
    def _party_contact(party: dict, cam: dict) -> str | None:
        contacts = party.get("contacts") or {}
        return contacts.get(cam.get("ward")) or contacts.get("default")

    def report(self, st: AgentState) -> AgentState:
        cam = st["camera"]
        facts = {
            "camera": cam["id"], "location": cam["name"], "ward": cam.get("ward"),
            "gps": f"{cam.get('lat')}, {cam.get('lon')}", "time_utc": st["ts"],
            "status": st["status"], "action": st["action"],
            "evidence": st["reasons"],
            "vlm_description": (st.get("vlm") or {}).get("description"),
            "hazards": (st.get("vlm") or {}).get("hazards"),
            "needs_human_review": st.get("needs_review", False),
        }
        text = None
        if self.vlm and st["action"] != "resolve":
            try:
                text = self.vlm.write_report(facts, self.cfg.get("report_language", "English"))
            except Exception:
                text = None
        if not text:
            text = self._template(facts)
        footer = (f"\n\n---\nIncident #{st['incident_id']} | {cam['id']} | {cam['name']} | Ward {cam.get('ward')}"
                  f"\nGPS {facts['gps']} | {st['ts']}\nEvidence:\n- " + "\n- ".join(st["reasons"]))
        if st.get("needs_review"):
            footer += "\nNOTE: automatic assessment uncertain - please verify the attached image."
        body = text + footer
        self.store.update_incident(st["incident_id"], report=body)
        return {"report": body, "trace": ["report"]}

    @staticmethod
    def _template(f: dict) -> str:
        if f["action"] == "resolve":
            return (f"Boom at {f['location']} now appears clear (status {f['status']}). "
                    f"The incident is closed automatically based on camera confirmation.")
        return (f"The trash boom at {f['location']} (ward {f['ward']}) is {f['status']}. "
                f"{f.get('vlm_description') or ''} Please send a cleaning crew to clear the boom "
                f"before waste overflows into the sea.")

    def notify(self, st: AgentState) -> AgentState:
        auth = self.cfg["authorities"][st["camera"]["authority"]]
        prefix = {"notify": "[ACTION]", "renotify": "[REMINDER]", "escalate": "[ESCALATION]",
                  "resolve": "[RESOLVED]"}[st["action"]]
        subject = f"{prefix} Boom {st['status']} - {st['camera']['name']} (incident #{st['incident_id']})"
        res = self.notifier.send(st["incident_id"], auth, subject, st["report"], Path(st["snapshot"]),
                                 escalate=st["action"] == "escalate")
        if any(r["ok"] for r in res):
            self.store.update_incident(st["incident_id"], last_notified_ts=now_iso())
        return {"notifications": res, "trace": [f"notify:{sum(r['ok'] for r in res)}/{len(res)} ok"]}

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(AgentState)
        for name in ("capture", "quality_gate", "detect", "assess", "fuse", "persist", "decide", "route", "report", "notify"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "capture")
        g.add_edge("capture", "quality_gate")
        g.add_conditional_edges("quality_gate", lambda s: "persist" if s.get("skip_reason") else "detect",
                                {"persist": "persist", "detect": "detect"})
        g.add_edge("detect", "assess")
        g.add_edge("assess", "fuse")
        g.add_edge("fuse", "persist")
        g.add_conditional_edges("persist", lambda s: "end" if s.get("skip_reason") else "decide",
                                {"end": END, "decide": "decide"})
        g.add_edge("decide", "route")
        g.add_conditional_edges(
            "route",
            lambda s: "report" if s["action"] in ("notify", "renotify", "escalate", "resolve") else "end",
            {"report": "report", "end": END})
        g.add_edge("report", "notify")
        g.add_edge("notify", END)
        return g.compile()

    def run(self, camera_id: str, frame=None) -> AgentState:
        try:
            out = self.graph.invoke({"camera_id": camera_id, "frame": frame, "trace": []})
        except Exception:
            traceback.print_exc()
            raise
        out.pop("frame", None)
        if "yolo" in out:
            out["yolo"] = {k: v for k, v in out["yolo"].items() if k not in ("annotated", "detections")}
        return out
