"""Settings (override any value with an environment variable of the same name, prefixed PP_)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default):
    v = os.environ.get(f"PP_{name}")
    return type(default)(v) if v is not None else default


OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
# Qwen3-VL 4B is also a strong text model; sharing it with the vision agent keeps a single
# model in RAM on a 16 GB laptop. Set PP_CHAT_MODEL=qwen3:4b to use the text-only model.
CHAT_MODEL = _env("CHAT_MODEL", "qwen3-vl:4b")
# Used only while CHAT_MODEL is not installed (e.g. still downloading). Empty = no fallback.
FALLBACK_CHAT_MODEL = _env("FALLBACK_CHAT_MODEL", "llama3.2:3b")
EMBED_MODEL = _env("EMBED_MODEL", "qwen3-embedding:0.6b")
# auto = use cloud API keys from .env when present (fast), else local; local = never call the cloud
LLM_MODE = _env("LLM_MODE", "auto")
# If the embedder is busy (e.g. the vision agent is using Ollama), fall back to keyword search quickly
EMBED_TIMEOUT = _env("EMBED_TIMEOUT", 8.0)

KNOWLEDGE_DIR = ROOT / "knowledge"
PRICES_FILE = ROOT / "data" / "prices.json"
CHROMA_DIR = ROOT / "data" / "chroma"
DB_PATH = ROOT / "data" / "plasticpay.db"
COLLECTION = "plasticpay_kb"

TOP_K = _env("TOP_K", 3)
CHUNK_LIMIT = _env("CHUNK_LIMIT", 700)          # chars of each retrieved chunk sent to the LLM
CHUNK_CHARS = 900
HISTORY_TURNS = _env("HISTORY_TURNS", 4)        # recent messages kept verbatim
SUMMARIZE_AFTER = _env("SUMMARIZE_AFTER", 12)   # older messages folded into a rolling summary
MAX_INPUT_CHARS = 800
NUM_CTX = _env("NUM_CTX", 4096)
MAX_ANSWER_TOKENS = _env("MAX_ANSWER_TOKENS", 420)  # Devanagari uses more tokens per word
LLM_TIMEOUT = _env("LLM_TIMEOUT", 240)

RATE_LIMIT_PER_SESSION = (20, 300)   # 20 messages / 5 minutes
RATE_LIMIT_PER_IP = (60, 300)
SESSION_RETENTION_DAYS = 90
