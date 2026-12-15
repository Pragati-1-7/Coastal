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
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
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
                    "vlm": out.get("vlm"), "seconds": round(time.time() - t0, 1)})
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


@app.get("/snap/{name}")
def snap(name: str):
    p = (snap_dir / name).resolve()
    if p.parent != snap_dir or not p.exists():  # no path traversal
        raise HTTPException(404)
    return FileResponse(p)


# ------------------------------------------------------------------ page
def badge(s: str) -> str:
    return f'<span class="b" style="background:{BADGE.get(s, "#555")}">{html.escape(s or "")}</span>'


@app.get("/", response_class=HTMLResponse)
def index():
    cams = {c["id"]: c for c in cfg["cameras"]}
    latest = {}
    for o in store.list_observations(300):
        latest.setdefault(o["camera_id"], o)
    cards = ""
    for cid, c in cams.items():
        o = latest.get(cid)
        if not o:
            cards += f'<div class="card"><h3>{html.escape(c["name"])}</h3><p>No samples yet</p></div>'
            continue
        vlm = json.loads(o["vlm_json"] or "null") or {}
        name = Path(o["snapshot"] or "").name
        cards += (f'<div class="card"><h3>{html.escape(c["name"])}</h3>{badge(o["status"])} '
                  f'<small>{o["ts"]} via {o["source"]}{" - needs review" if o["needs_review"] else ""}</small>'
                  f'<a href="/snap/{name}" target="_blank"><img src="/snap/{name}"></a>'
                  f'<p>{html.escape(vlm.get("description", ""))}</p></div>')
    rows = "".join(
        f'<tr><td>#{i["id"]}</td><td>{html.escape(cams.get(i["camera_id"], {}).get("name", i["camera_id"]))}</td>'
        f'<td>{badge(i["status"])}</td><td>{i["opened_ts"]}</td><td>{i["closed_ts"] or ""}</td>'
        f'<td><details><summary>report</summary><pre>{html.escape(i["report"] or "")}</pre></details></td></tr>'
        for i in store.list_incidents())
    options = "".join(f'<option value="{html.escape(c)}">{html.escape(v["name"])} ({html.escape(c)})</option>'
                      for c, v in cams.items())
    accept = ",".join(sorted(IMG_EXT | VIDEO_EXT))
    return PAGE.format(cards=cards, rows=rows, options=options, accept=accept,
                       per_hour=3600 // cfg["sampling"]["interval_seconds"], max_mb=MAX_UPLOAD_MB,
                       colors=json.dumps(BADGE))


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Plastify Control Room</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;background:#f4f6f8;color:#1b2631}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:16px}}
.card{{background:#fff;border-radius:10px;padding:14px;box-shadow:0 1px 3px #0002}}
.card img{{width:100%;border-radius:6px;margin-top:8px}}.b{{color:#fff;padding:2px 8px;border-radius:10px;font-size:12px}}
table{{width:100%;background:#fff;border-collapse:collapse;margin-top:16px}}td,th{{padding:8px;border-bottom:1px solid #eee;text-align:left;vertical-align:top}}
pre{{white-space:pre-wrap;font-size:12px;max-width:600px}}
#up{{display:flex;flex-wrap:wrap;gap:10px;align-items:center}}#up select,#up input{{font-size:15px;padding:6px}}
#drop{{border:2px dashed #90a4ae;border-radius:10px;padding:18px;text-align:center;flex-basis:100%;cursor:pointer;background:#fafcfd}}
#drop.over{{background:#e3f2fd;border-color:#1e88e5}}#preview{{max-height:180px;border-radius:6px;display:none;margin-top:8px}}
button{{background:#1b5e20;color:#fff;border:0;border-radius:8px;padding:9px 16px;font-size:15px;cursor:pointer}}
button:disabled{{opacity:.5}}.res{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px;margin-top:12px}}
.res img{{width:100%;border-radius:6px}}.muted{{color:#607d8b;font-size:13px}}</style></head><body>
<h1>Plastify Control Room</h1><p class="muted">Boom cameras sampled {per_hour}x per hour.</p>

<div class="card"><h2>Analyse an image or video</h2>
<form id="up">
  <label>Camera / boom <select name="camera_id">{options}</select></label>
  <label><input type="checkbox" name="use_vlm" checked> Use Qwen VLM</label>
  <label>Video frames to sample <input type="number" name="frames" min="1" max="10" value="3" style="width:60px"></label>
  <div id="drop">Drop an image or video here, or click to choose (max {max_mb} MB)
    <input type="file" name="file" id="file" accept="{accept}" hidden><div id="fname" class="muted"></div>
    <img id="preview"></div>
  <button id="go" type="submit" disabled>Analyse</button><span id="st" class="muted"></span>
</form>
<div id="results" class="res"></div></div>

<h2>Live booms</h2><div class="grid">{cards}</div><h2>Incidents</h2>
<table><tr><th>ID</th><th>Boom</th><th>Status</th><th>Opened (UTC)</th><th>Closed</th><th></th></tr>{rows}</table>
<script>
const $=s=>document.querySelector(s), fileIn=$('#file'), drop=$('#drop');
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
const COLORS={colors};
drop.onclick=()=>fileIn.click();
drop.ondragover=e=>{{e.preventDefault();drop.classList.add('over')}};
drop.ondragleave=()=>drop.classList.remove('over');
drop.ondrop=e=>{{e.preventDefault();drop.classList.remove('over');fileIn.files=e.dataTransfer.files;picked()}};
fileIn.onchange=picked;
function picked(){{const f=fileIn.files[0]; if(!f) return; $('#fname').textContent=f.name+' ('+(f.size/1048576).toFixed(1)+' MB)';
  const p=$('#preview'); if(f.type.startsWith('image/')){{p.src=URL.createObjectURL(f);p.style.display='inline'}} else p.style.display='none';
  $('#go').disabled=false;}}
$('#up').onsubmit=async e=>{{e.preventDefault(); const fd=new FormData(e.target); fd.set('use_vlm',e.target.use_vlm.checked);
  $('#go').disabled=true; $('#st').textContent='Uploading...'; $('#results').innerHTML='';
  const r=await fetch('/api/analyze',{{method:'POST',body:fd}}); const j=await r.json();
  if(!r.ok){{$('#st').textContent='Error: '+(j.detail||r.status); $('#go').disabled=false; return;}}
  poll(j.job_id);}};
async function poll(id){{const t0=Date.now();
  while(true){{const j=await (await fetch('/api/jobs/'+id)).json(); render(j);
    const secs=Math.round((Date.now()-t0)/1000);
    $('#st').textContent=j.status==='queued'?'Queued...':j.status==='running'?`Analysing ${{j.results.length}}/${{j.total??'?'}} frames... ${{secs}}s (VLM on CPU can take 1-3 min per frame)`:
      j.status==='error'?'Error: '+j.error:'Done in '+secs+'s. Refresh the page to see updated incidents.';
    if(j.status==='done'||j.status==='error'){{$('#go').disabled=false;break;}}
    await new Promise(r=>setTimeout(r,2000));}}}}
function render(j){{$('#results').innerHTML=j.results.map(r=>`<div class="card">
  <span class="b" style="background:${{COLORS[r.status]||'#555'}}">${{esc(r.status)}}</span>
  ${{r.video_time_s!=null?`<small> at ${{r.video_time_s}} s</small>`:''}} <small>action: <b>${{esc(r.action||'none')}}</b>${{r.needs_review?' - needs review':''}} (${{r.seconds}}s)</small>
  ${{r.snapshot?`<a href="/snap/${{r.snapshot}}" target="_blank"><img src="/snap/${{r.snapshot}}"></a>`:''}}
  ${{r.vlm?`<p>${{esc(r.vlm.description)}}</p>`:''}}
  <ul class="muted">${{(r.reasons||[]).map(x=>`<li>${{esc(x)}}</li>`).join('')}}</ul></div>`).join('');}}
</script></body></html>"""
