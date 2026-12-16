# Plastify + PlasticPay
**Techfest IIT Bombay InnovateX 2026-27, Theme 3: rising plastic pollution in coastal cities**

Most of the plastic on Mumbai's coast comes down the nallahs (open drains). Booms catch it, but nobody
knows when they overflow, and families along the nallahs dump waste because nobody pays them not to.
This repo has two separate projects that run **fully offline on a laptop** with local Qwen models.

| Project | What it does | For |
|---|---|---|
| [**plastify-vision-agent**](plastify-vision-agent/) | Cameras on nallah booms send 1-2 frames per hour. A **YOLO + Qwen3-VL + LangGraph** agent judges whether waste is piling up, alerts the ward office, escalates if nobody cleans, and closes the ticket once the camera sees the boom clean. | BMC ward cleaning teams |
| [**plasticpay-rag-app**](plasticpay-rag-app/) | Mobile web app where nallah-side families **sell sorted waste for money**. A multilingual (English / Hindi / Marathi / Hinglish) **RAG chatbot** explains prices, buyers, collection days and safety. Includes a price list, an earnings calculator and pickup booking. | Slum households, waste pickers |

## Quick start (Windows): 2 double-clicks

1. **Download** the repo: green **Code** button → **Download ZIP** → unzip (or `git clone https://github.com/Pragati-1-7/Coastal.git`).
2. **Double-click `setup.bat`.** It installs everything; first time takes about 15-30 min, mostly the ~4 GB model download.
   - If Python or Ollama is missing, it offers to install them for you (press **Y**).
   - If the internet drops, just run it again; downloads resume.
3. **Double-click `start.bat`.** Two browser tabs open:
   - **http://localhost:8000**: PlasticPay chat app (try the language switch, the Prices tab and "Sell")
   - **http://localhost:8100**: Plastify control room (upload a nallah photo/video, or run the cameras)

**Faster chat for demos:** open `plasticpay-rag-app/.env` and paste 3-4 API keys (Groq, Gemini, OpenRouter,
OpenAI or Anthropic). The chatbot rotates through them and falls back to the local model if all run out.

Needs Windows 10/11, about 8 GB of free disk space and 16 GB RAM (8 GB works, slowly). No GPU needed.

To fill the control room with the sample cameras (real nallah photos in `plastify-vision-agent/samples`):
```powershell
cd plastify-vision-agent
.\.venv\Scripts\python main.py once      # sample every camera once
.\.venv\Scripts\python main.py run       # keep sampling every 30 min
```

## Quick start (macOS / Linux)
```bash
git clone https://github.com/Pragati-1-7/Coastal.git && cd Coastal
chmod +x setup.sh start.sh
./setup.sh
./start.sh
```

## Models (all local, via Ollama)
| Model | Size | Used for |
|---|---|---|
| `qwen3-vl:4b` | 3.3 GB | judging boom/nallah frames **and** answering chat (one shared model) |
| `qwen3-embedding:0.6b` | 0.6 GB | multilingual search over the knowledge base |
| `plastify-vision-agent/models/best.pt` | 19 MB | the team's YOLO11s detector (Glass / Metal / Plastic / Trash) |
| `plastify-vision-agent/models/face_detection_yunet_2023mar.onnx` | 0.2 MB | blurs faces before frames are stored (OpenCV Zoo, MIT licence) |

On a CPU-only laptop a camera frame takes about 12 s and a chat answer about 30 s.

## Tests
```powershell
cd plastify-vision-agent; .\.venv\Scripts\python evals\run_evals.py; .\.venv\Scripts\python evals\photo_eval.py
cd ..\plasticpay-rag-app; .\.venv\Scripts\python evals\run_evals.py
```
| Suite | Result |
|---|---|
| Vision agent logic + real-model checks | all pass |
| Vision on 12 labelled real nallah photos | 9/9 labelled correct (4/4 alerts, 0 false alarms) |
| Chatbot offline + live Qwen answers | 77/77 |

See each project's README for the architecture, guardrails and configuration.

## Troubleshooting
- **`ollama` not found after installing:** open a new terminal so PATH updates.
- **Model download keeps failing:** re-run `ollama pull qwen3-vl:4b`; it resumes.
- **Port already in use:** edit the port in `start.ps1` / `start.sh`.
- **"Windows protected your PC" on the .bat:** click *More info* → *Run anyway* (the scripts are plain text; read them first if you like).
- **Python installed but not found:** close the window and double-click `setup.bat` again so PATH refreshes.
- **Chat says "assistant is busy":** Ollama isn't running or the model isn't downloaded; check `ollama list`.

## What's in the repo
```
setup.bat / start.bat        double-click install and start (Windows)
setup.ps1 / start.ps1        the same, as PowerShell scripts
setup.sh  / start.sh         macOS / Linux
plastify-vision-agent/       camera agent, dashboard, evals, sample nallah photos, YOLO weights
plasticpay-rag-app/          chat web app, knowledge base, price list, evals
Team_NoName_PPT.pptx         pitch deck
```
