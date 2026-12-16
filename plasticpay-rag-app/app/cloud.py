"""Cloud LLM pool with failover, for fast answers in demos.

Keys live in plasticpay-rag-app/.env (git-ignored), one block per key, tried in order:

    LLM_1_PROVIDER=groq            # groq | gemini | openrouter | openai | anthropic | custom
    LLM_1_MODEL=llama-3.3-70b-versatile
    LLM_1_KEY=gsk_...
    LLM_2_PROVIDER=gemini
    LLM_2_MODEL=gemini-2.5-flash
    LLM_2_KEY=...
    # LLM_n_BASE_URL=https://...   # only for provider=custom (any OpenAI-compatible API)

If a key is rate-limited (429), out of credit, rejected (401/403) or slow, the next key is tried;
if every key fails, the caller falls back to the local Ollama model. Only already-redacted text
(phone numbers, Aadhaar, UPI etc. replaced by placeholders) is ever sent.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import httpx

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openrouter": "https://openrouter.ai/api/v1",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
}


class AllKeysFailed(RuntimeError):
    pass


@dataclass
class Slot:
    n: int
    provider: str
    model: str
    key: str
    base_url: str
    cool_until: float = 0.0
    disabled: bool = False
    last_error: str = ""
    ok: int = 0
    fail: int = 0

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model} (key {self.n})"

    def public(self) -> dict:
        now = time.time()
        state = "disabled" if self.disabled else ("cooling" if self.cool_until > now else "ready")
        return {"slot": self.n, "provider": self.provider, "model": self.model, "state": state,
                "ok": self.ok, "fail": self.fail, "last_error": self.last_error,
                "key": self.key[:4] + "..." + self.key[-2:] if len(self.key) > 8 else "***"}


def _read_env_file() -> dict:
    out = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.split(" #")[0].strip().strip('"').strip("'")
    return out


def load_slots() -> list[Slot]:
    env = {**_read_env_file(), **os.environ}
    slots = []
    for n in range(1, 10):
        key, prov = env.get(f"LLM_{n}_KEY", ""), env.get(f"LLM_{n}_PROVIDER", "").lower()
        if not key or not prov or key.startswith("PASTE"):
            continue
        base = env.get(f"LLM_{n}_BASE_URL") or BASE_URLS.get(prov, "")
        model = env.get(f"LLM_{n}_MODEL", "")
        if base and model:
            slots.append(Slot(n, prov, model, key, base.rstrip("/")))
    return slots


class CloudPool:
    def __init__(self):
        self.slots = load_slots()
        self.lock = threading.Lock()
        self.connect_timeout = float(os.environ.get("PP_CLOUD_CONNECT_TIMEOUT", 6))
        self.first_token_timeout = float(os.environ.get("PP_CLOUD_TIMEOUT", 20))
        self.last_used = ""

    @property
    def available(self) -> bool:
        return any(not s.disabled for s in self.slots)

    def _candidates(self) -> list[Slot]:
        now = time.time()
        live = [s for s in self.slots if not s.disabled]
        ready = [s for s in live if s.cool_until <= now]
        return ready or sorted(live, key=lambda s: s.cool_until)  # all cooling: try the soonest anyway

    def _mark_failed(self, s: Slot, status: int | None, err: str):
        with self.lock:
            s.fail += 1
            s.last_error = err[:160]
            if status in (401, 403):
                s.disabled = True                     # bad / revoked key
            elif status == 429 or status == 402:
                s.cool_until = time.time() + 60       # rate limit / quota: rest this key
            else:
                s.cool_until = time.time() + 20       # timeout / 5xx

    # -- request builders -------------------------------------------------
    def _request(self, s: Slot, messages: list[dict], options: dict, stream: bool) -> tuple[str, dict, dict]:
        max_tokens = int(options.get("num_predict", 420))
        temp = float(options.get("temperature", 0.2))
        if s.provider == "anthropic":
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            msgs = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
            body = {"model": s.model, "max_tokens": max_tokens, "temperature": temp, "messages": msgs, "stream": stream}
            if system:
                body["system"] = system
            headers = {"x-api-key": s.key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
            return f"{s.base_url}/messages", headers, body
        body = {"model": s.model, "messages": messages, "max_tokens": max_tokens, "temperature": temp,
                "top_p": float(options.get("top_p", 0.9)), "stream": stream}
        headers = {"Authorization": f"Bearer {s.key}", "content-type": "application/json"}
        return f"{s.base_url}/chat/completions", headers, body

    @staticmethod
    def _delta(provider: str, data: dict) -> str:
        if provider == "anthropic":
            if data.get("type") == "content_block_delta":
                return data.get("delta", {}).get("text", "") or ""
            return ""
        ch = (data.get("choices") or [{}])[0]
        return (ch.get("delta") or {}).get("content") or ""

    # -- public API -------------------------------------------------------
    def stream(self, messages: list[dict], options: dict) -> Iterator[str]:
        """Yields text pieces. Fails over to the next key until the first token arrives."""
        errors = []
        for s in self._candidates():
            url, headers, body = self._request(s, messages, options, stream=True)
            timeout = httpx.Timeout(self.first_token_timeout, connect=self.connect_timeout)
            try:
                with httpx.Client(timeout=timeout) as client, client.stream("POST", url, headers=headers, json=body) as r:
                    if r.status_code != 200:
                        txt = r.read().decode("utf-8", "replace")
                        self._mark_failed(s, r.status_code, f"HTTP {r.status_code}: {txt}")
                        errors.append(f"{s.name}: HTTP {r.status_code}")
                        continue
                    got = False
                    for line in r.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        try:
                            piece = self._delta(s.provider, json.loads(payload))
                        except json.JSONDecodeError:
                            continue
                        if piece:
                            if not got:
                                got = True
                                self.last_used = s.name
                            yield piece
                    if got:
                        with self.lock:
                            s.ok += 1
                        return
                    self._mark_failed(s, None, "empty response")
                    errors.append(f"{s.name}: empty")
            except httpx.HTTPError as e:
                if "got" in locals() and got:   # broke mid-answer: let the caller handle it
                    raise
                self._mark_failed(s, None, f"{type(e).__name__}: {e}")
                errors.append(f"{s.name}: {type(e).__name__}")
        raise AllKeysFailed("; ".join(errors) or "no cloud keys configured")

    def complete(self, messages: list[dict], options: dict) -> str:
        return "".join(self.stream(messages, options))

    def status(self) -> dict:
        return {"configured": len(self.slots), "last_used": self.last_used, "keys": [s.public() for s in self.slots]}


_pool: CloudPool | None = None


def pool() -> CloudPool:
    global _pool
    if _pool is None:
        _pool = CloudPool()
    return _pool
