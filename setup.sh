#!/usr/bin/env bash
# One-command setup for macOS / Linux.
#   ./setup.sh               # everything
#   ./setup.sh --skip-models # skip the ~4 GB Ollama downloads
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
step() { printf '\n\033[36m==> %s\033[0m\n' "$1"; }

step "Checking Python (3.10+ needed)"
PY="$(command -v python3 || command -v python || true)"
[ -n "$PY" ] || { echo "Python 3.10+ not found."; exit 1; }
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || { echo "Python 3.10+ needed."; exit 1; }

step "Checking Ollama"
command -v ollama >/dev/null || { echo "Install Ollama from https://ollama.com/download (Linux: curl -fsSL https://ollama.com/install.sh | sh)"; exit 1; }

for proj in plastify-vision-agent plasticpay-rag-app; do
  step "Creating virtual environment for $proj"
  [ -d "$ROOT/$proj/.venv" ] || "$PY" -m venv "$ROOT/$proj/.venv"
  VPY="$ROOT/$proj/.venv/bin/python"
  "$VPY" -m pip install --upgrade pip --quiet
  if [ "$proj" = "plastify-vision-agent" ] && [ "$(uname)" = "Linux" ] && ! command -v nvidia-smi >/dev/null; then
    # no NVIDIA GPU: use the small CPU build of torch instead of the 2 GB CUDA one
    "$VPY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  fi
  "$VPY" -m pip install -r "$ROOT/$proj/requirements.txt"
done

[ -f "$ROOT/plasticpay-rag-app/.env" ] || cp "$ROOT/plasticpay-rag-app/.env.example" "$ROOT/plasticpay-rag-app/.env"

if [ "${1:-}" != "--skip-models" ]; then
  step "Downloading local Qwen models via Ollama (~4 GB, resumes if interrupted)"
  for m in qwen3-vl:4b qwen3-embedding:0.6b; do
    for i in 1 2 3 4 5; do ollama pull "$m" && break || { echo "retrying ($i/5)"; sleep 5; }; done
  done
  step "Building the chatbot knowledge base"
  (cd "$ROOT/plasticpay-rag-app" && .venv/bin/python ingest.py)
fi

step "Done. Start everything with: ./start.sh"
