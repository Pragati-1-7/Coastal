# Plastify Vision Agent: nallah boom monitoring (YOLO + local Qwen VLM + LangGraph)

Cameras on existing trash booms send **1-2 frames per hour**. For each frame an agentic
LangGraph pipeline decides whether the boom is empty, filling or overflowing. When it needs
cleaning, the pipeline notifies the responsible ward office, escalates if nobody acts, and closes
the ticket on its own once the camera sees the boom clean again.

```
capture ─► quality_gate ──(dark / blurred)──► persist ─► END
               │
             detect (YOLO best.pt: Glass/Metal/Plastic/Trash)
               │
             assess (Qwen3-VL 4B via Ollama, strict JSON schema)
               │
             fuse (guardrails: VLM judges, YOLO cross-checks)
               │
             persist (SQLite + annotated, face-blurred snapshot)
               │
             decide (incident state machine)
               ├─ notify / renotify / escalate / resolve ─► report (VLM writes from verified facts) ─► notify ─► END
               └─ none / suppressed ─► END
```

## Who does what: per-party work orders
Qwen3-VL returns structured facts for every frame: status, % of water covered, flow blocked, water
condition (clear / murky / black sewage / oily sheen / foamy / discoloured), a fixed list of hazards
(medical or sharp waste, dead animal, oil or chemical, foam, sewage, fire or smoke, debris, batteries,
water hyacinth), dumping on the bank, and the dominant waste. The agent's `route` step turns these
into separate tasks, so each department only sees what it can act on:

| Finding | Party (dashboard panel) | Priority |
|---|---|---|
| Uncertain / wrong-scene frame | Plastify control room (human review) | P2 |
| HIGH / OVERFLOWING waste | Solid Waste Management boom crew | P1-P2 |
| Water flow blocked | Storm Water Drains dept | P1 |
| Oily, foamy or discoloured water | Pollution Control Board | P2 |
| Syringes / medical waste | Public Health (biomedical handler) | P1 |
| Dead animal, sewage overflow | Public Health & Pest Control | P2 |
| Fire or smoke, dumping on the bank | Ward office | P1 / P3 |
| Mostly plastic waste | PlasticPay collectors (collection drive upstream) | P3 |

Each party gets its own notification (ward-specific contacts in `config.yaml` -> `parties`) and its own
dashboard panel with Acknowledge / Mark done / Dismiss buttons. Repeat sightings update the same task
instead of creating new ones, and cleaning tasks close automatically when the camera sees the boom clear;
pollution and health tasks stay open until a person closes them.

## Why it is cheap
- A camera is opened only at sampling time: one frame is grabbed, then the stream is released.
- Frames are checked for darkness and blur before any model runs (night frames are skipped).
- The VLM gets a 1024 px image and unloads 2 minutes after use (`keep_alive`), so RAM is free between samples.
- Snapshots are stored at 1600 px, JPEG quality 80, and purged after 30 days.

## Guardrails
| Risk | What the agent does |
|---|---|
| VLM hallucination or bad JSON | Pydantic schema validation, one repair attempt, then YOLO-only fallback |
| VLM down or timeout | Falls back to YOLO rules; the report says so |
| YOLO false positives (people, wrong scene) | If the VLM says no boom is visible, the frame is UNCLEAR: **no alert**, flagged for human review |
| YOLO and VLM disagree by 2+ levels | VLM wins and the observation is flagged `needs_review` |
| Water flow blocked | Raised to at least HIGH |
| Alert spam | One incident per camera, renotify cooldown (default 3 h) |
| Nobody cleans | Escalates to the escalation contact after N consecutive HIGH/OVERFLOWING samples |
| Fake "cleaned" claims | Incidents close only when the camera itself sees LOW/EMPTY |
| Privacy | Faces blurred (YuNet) before storage, sending or VLM |
| Secrets | SMTP and webhook credentials only from env vars |
| Report hallucination | Report LLM gets only verified facts; evidence list appended verbatim |

## Setup
```powershell
cd plastify-vision-agent
python -m venv .venv          # or just run ..\setup.ps1 from the repo root
.venv\Scripts\pip install -r requirements.txt
ollama pull qwen3-vl:4b
```
The YuNet face model goes in `models/face_detection_yunet_2023mar.onnx` (already downloaded).

## Run
```powershell
.venv\Scripts\python main.py once              # sample every camera once
.venv\Scripts\python main.py once --camera CAM-MITHI-01 --image path\to\boom.jpg
.venv\Scripts\python main.py once --no-vlm     # YOLO-only mode
.venv\Scripts\python main.py run               # scheduler (interval in config.yaml)
.venv\Scripts\python main.py dashboard         # http://127.0.0.1:8100
.venv\Scripts\python main.py once --camera CAM-MITHI-01 --video clip.mp4 --frames 3
```

### Upload images or videos
In the dashboard, pick the boom or camera, drop or choose an image (`.jpg .png .webp …`) or a
video (`.mp4 .mov .avi .mkv .webm`), and press **Analyse**. A video is not processed frame by
frame: N evenly spaced frames (default 3, max 10) go through the same LangGraph agent, so incidents,
notifications and snapshots behave exactly as for a live camera. Jobs run one at a time in the
background; the page shows each frame's status, VLM description and evidence.
API: `POST /api/analyze` (multipart: `file`, `camera_id`, `use_vlm`, `frames`), then `GET /api/jobs/{id}`.
Uploads are limited to 300 MB, saved under server-generated names, and limited to image or video types.

## Evals
```powershell
.venv\Scripts\python evals\run_evals.py --fast   # 14 agent-logic checks, scripted models, ~2 s
.venv\Scripts\python evals\run_evals.py          # + 8 checks with real YOLO and Qwen3-VL, ~2-3 min
```
Part A drives the real LangGraph with a scripted detector and VLM through every branch:
overflow notifies, the repeat is suppressed, the 3rd in a row escalates, a clean boom closes the
incident, a wrong scene raises no alert, VLM failure falls back to YOLO, disagreement is flagged,
blocked flow is raised to HIGH, and dark or blurred frames are skipped. Part B checks the real
models: YOLO, face blurring, schema-valid Qwen JSON, wrong-scene rejection, report writing and
video sampling. Results go to `evals/report.json`.

### Real-photo eval
```powershell
.venv\Scripts\python evals\photo_eval.py
```
12 freely licensed Commons photos of Indian nallahs, canals and rivers (`samples/commons`, credits in
`ATTRIBUTION.md`), each labelled by a person as *alert*, *no alert* or *ambiguous* (`labels.json`).
Current result: **9/9 labelled photos correct**: 4/4 garbage-filled nallahs raise an alert, including
the Oshiwara river in Mumbai, and 5/5 clean or near-clean scenes do not (a clean canal, the Mithi river,
a single bottle, a waste picker's boat). About 12 s per frame on CPU.

What this eval caught and fixed:
- Qwen3-VL ignores `think=False` and wrote ~2,000 hidden reasoning tokens per frame (5 min, timeouts).
  An empty pre-filled `<think></think>` turn brings it to about 10 s.
- "No boom in view" was treated as a wrong scene, so garbage-filled nallahs were silently dropped. The
  VLM now reports `waterway_visible` separately; only a frame with no water channel is a wrong scene.
- A waste picker's boat full of collected bags was read as an overflowing boom. The prompt now says
  waste inside boats, carts or sacks is being collected, not floating.

## Configure
`config.yaml` holds cameras (file, folder, RTSP/HTTP URL or webcam index), the responsible
authority for each boom, thresholds, sampling interval and notification channels
(`console`, `outbox`, `email`, `webhook`). For a demo, point a camera's `source` at a folder of
boom photos; each sample then picks a random frame.

The demo cameras point at `samples/commons`, so `main.py run` and `main.py once` analyse real nallah
photos. `DSC00455.JPG` and `DSC00456.JPG` in the parent folder are team photos, kept as the test for
the "wrong scene" guardrail.
