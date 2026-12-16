"""Control-room dashboard: live boom status, incidents, and manual image/video upload.

Uploads run through exactly the same LangGraph agent as the scheduled cameras, in a
single background worker (one job at a time: the VLM runs on CPU)."""
from __future__ import annotations

import html
import json
import queue
import threading
import time
import uuid
from pathlib import Path

import cv2
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from .camera import IMG_EXT, VIDEO_EXT, sample_video
from .config import load_config
from .storage import Store

cfg = load_config()
store = Store(cfg.path(cfg["storage"]["db_path"]))
snap_dir = cfg.path(cfg["storage"]["snapshots_dir"]).resolve()
upload_dir = cfg.path(cfg["storage"].get("uploads_dir", "data/uploads")).resolve()
upload_dir.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_MB = 300
app = FastAPI(title="Plastify Control Room")

BADGE = {"EMPTY": "#2e7d32", "LOW": "#2e7d32", "MODERATE": "#f9a825", "HIGH": "#ef6c00",
         "OVERFLOWING": "#c62828", "UNCLEAR": "#757575", "OPEN": "#ef6c00", "ESCALATED": "#c62828",
         "CLOSED": "#2e7d32"}

# ------------------------------------------------------------------ agent worker
_agents: dict[bool, object] = {}
_agent_lock = threading.Lock()
jobs: dict[str, dict] = {}
_q: queue.Queue = queue.Queue()


def get_agent(use_vlm: bool):
    from .graph import PlastifyAgent  # heavy import (torch / ultralytics)
    with _agent_lock:
        if use_vlm not in _agents:
            other = next(iter(_agents.values()), None)
            _agents[use_vlm] = PlastifyAgent(cfg, detector=other.detector if other else None,
                                             vlm=None if use_vlm else False)
        return _agents[use_vlm]


def _worker():
    while True:
        job_id = _q.get()
        job = jobs[job_id]
        job["status"] = "running"
        try:
            agent = get_agent(job["use_vlm"])
            path = Path(job["path"])
            if path.suffix.lower() in VIDEO_EXT:
                frames = sample_video(path, job["frames"])
                if not frames:
                    raise ValueError("no readable frames in video")
            else:
                img = cv2.imread(str(path))
                if img is None:
                    raise ValueError("cannot read image")
                frames = [(None, img)]
            job["total"] = len(frames)
            for t, frame in frames:
                t0 = time.time()
                out = agent.run(job["camera_id"], frame)
                job["results"].append({
                    "video_time_s": t, "status": out.get("status"), "action": out.get("action"),
                    "needs_review": out.get("needs_review"), "reasons": out.get("reasons"),
                    "incident_id": out.get("incident_id"), "trace": out.get("trace"),
                    "snapshot": Path(out["snapshot"]).name if out.get("snapshot") else None,
                    "vlm": out.get("vlm"), "tasks": out.get("tasks", []), "seconds": round(time.time() - t0, 1)})
            job["status"] = "done"
        except Exception as e:
            job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
        finally:
            job["finished"] = time.time()
            _q.task_done()


threading.Thread(target=_worker, daemon=True).start()


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), camera_id: str = Form(...),
                  use_vlm: bool = Form(True), frames: int = Form(3)):
    try:
        cfg.camera(camera_id)
    except KeyError:
        raise HTTPException(400, "unknown camera")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in IMG_EXT | VIDEO_EXT:
        raise HTTPException(400, f"unsupported file type {ext or '?'}; use an image or a video")
    job_id = uuid.uuid4().hex[:12]
    dest = upload_dir / f"{job_id}{ext}"  # server-chosen name: no path traversal from filenames
    size = 0
    with open(dest, "wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_MB << 20:
                f.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB} MB")
            f.write(chunk)
    jobs[job_id] = {"id": job_id, "camera_id": camera_id, "file": file.filename, "path": str(dest),
                    "kind": "video" if ext in VIDEO_EXT else "image", "use_vlm": use_vlm,
                    "frames": max(1, min(int(frames), 10)), "status": "queued", "results": [],
                    "total": None, "error": None, "created": time.time(), "queue_pos": _q.qsize()}
    _q.put(job_id)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    j = jobs.get(job_id)
    if not j:
        raise HTTPException(404)
    return {k: v for k, v in j.items() if k != "path"}


# ------------------------------------------------------------------ read APIs
@app.get("/api/incidents")
def incidents():
    return store.list_incidents()


@app.get("/api/observations")
def observations(limit: int = 50):
    return store.list_observations(min(limit, 500))


@app.get("/api/parties")
def parties():
    out = []
    for pid, p in cfg.get("parties", {}).items():
        active = store.list_tasks(pid, active_only=True, limit=500)
        out.append({"id": pid, "name": p.get("name", pid), "role": p.get("role", ""),
                    "open": sum(t["status"] == "OPEN" for t in active), "ack": sum(t["status"] == "ACK" for t in active),
                    "p1": sum(t["priority"] == "P1" for t in active)})
    return out


@app.get("/api/tasks")
def tasks(party: str | None = None, active: bool = False, limit: int = 100):
    if party and party not in cfg.get("parties", {}):
        raise HTTPException(404, "unknown party")
    cams = {c["id"]: c["name"] for c in cfg["cameras"]}
    rows = store.list_tasks(party, active_only=active, limit=min(limit, 500))
    for r in rows:
        r["camera_name"] = cams.get(r["camera_id"], r["camera_id"])
        r["snapshot"] = Path(r["snapshot"]).name if r["snapshot"] else None
    return rows


@app.post("/api/tasks/{task_id}")
def update_task(task_id: int, body: dict = Body(...)):
    status = str(body.get("status", "")).upper()
    if status not in ("ACK", "DONE", "DISMISSED", "OPEN"):
        raise HTTPException(400, "status must be ACK, DONE, DISMISSED or OPEN")
    note = body.get("note")
    note = str(note)[:300] if note else None
    if not store.set_task_status(task_id, status, note):
        raise HTTPException(404)
    return {"ok": True}


@app.post("/api/tasks/{task_id}/forward")
def forward_task(task_id: int):
    """Control room confirmed an AI-suspected hazard: create the real job for the responsible party."""
    from .notifier import Notifier
    t = store.get_task(task_id)
    if not t or not t["payload"] or t["status"] not in ("OPEN", "ACK"):
        raise HTTPException(404, "no open verification task with that id")
    job = json.loads(t["payload"])
    existing = store.open_task(t["camera_id"], job["party"], job["kind"])
    new_id = existing["id"] if existing else store.create_task(
        camera_id=t["camera_id"], incident_id=t["incident_id"], observation_id=t["observation_id"],
        snapshot=t["snapshot"], **{k: job[k] for k in ("party", "kind", "priority", "title", "instructions", "evidence")})
    store.set_task_status(task_id, "DONE", f"confirmed by control room, forwarded as task #{new_id}")
    if not existing:
        cam = cfg.camera(t["camera_id"])
        contacts = cfg.get("parties", {}).get(job["party"], {}).get("contacts", {})
        to = contacts.get(cam.get("ward")) or contacts.get("default")
        if to:
            Notifier(cfg["notify"], cfg.path(cfg["notify"]["outbox_dir"]), store).send(
                t["incident_id"], {"email": to}, f"[{job['priority']}] {job['title']} (task #{new_id}, confirmed)",
                f"{job['instructions']}\n\nConfirmed by the control room.\nEvidence: {job['evidence']}",
                Path(t["snapshot"]) if t["snapshot"] else None)
    return {"ok": True, "task_id": new_id}


@app.get("/api/booms")
def booms():
    latest = {}
    for o in store.list_observations(300):
        latest.setdefault(o["camera_id"], o)
    out = []
    for c in cfg["cameras"]:
        o = latest.get(c["id"])
        v = json.loads(o["vlm_json"] or "null") if o else None
        out.append({"id": c["id"], "name": c["name"], "ward": c.get("ward"),
                    "status": o["status"] if o else None, "ts": o["ts"] if o else None,
                    "source": o["source"] if o else None, "needs_review": bool(o and o["needs_review"]),
                    "snapshot": Path(o["snapshot"]).name if o and o["snapshot"] else None,
                    "description": (v or {}).get("description", ""), "water_condition": (v or {}).get("water_condition"),
                    "hazards": (v or {}).get("hazards", []), "fill_percent": (v or {}).get("fill_percent")})
    return out


@app.get("/snap/{name}")
def snap(name: str):
    p = (snap_dir / name).resolve()
    if p.parent != snap_dir or not p.exists():  # no path traversal
        raise HTTPException(404)
    return FileResponse(p)


# ------------------------------------------------------------------ page
@app.get("/", response_class=HTMLResponse)
def index():
    options = "".join(f'<option value="{html.escape(c["id"])}">{html.escape(c["name"])} ({html.escape(c["id"])})</option>'
                      for c in cfg["cameras"])
    page = PAGE
    for k, v in {"%OPTIONS%": options, "%ACCEPT%": ",".join(sorted(IMG_EXT | VIDEO_EXT)),
                 "%PER_HOUR%": str(3600 // cfg["sampling"]["interval_seconds"]), "%MAX_MB%": str(MAX_UPLOAD_MB),
                 "%COLORS%": json.dumps(BADGE)}.items():
        page = page.replace(k, v)
    return page


PAGE = (Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8")
