#!/usr/bin/env bash
# Start both apps (macOS / Linux). Ctrl+C stops both.
set -euo pipefail
cd "$(dirname "$0")"
ollama list >/dev/null 2>&1 || (ollama serve >/dev/null 2>&1 &)
(cd plasticpay-rag-app && .venv/bin/python -m uvicorn app.main:app --port 8000) &
(cd plastify-vision-agent && .venv/bin/python main.py dashboard --port 8100) &
trap 'kill 0' INT TERM
echo
echo "PlasticPay chat app   : http://localhost:8000"
echo "Plastify control room : http://localhost:8100"
wait
