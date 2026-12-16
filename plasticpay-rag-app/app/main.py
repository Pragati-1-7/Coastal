"""PlasticPay web app: chat (RAG), price list, earnings calculator, pickup booking."""
from __future__ import annotations

import json
import re

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import db, rag
from .config import ROOT
from .guardrails import redact_pii
from .prices import by_id, categories, estimate, load_prices

app = FastAPI(title="PlasticPay", version="1.0")
STATIC = ROOT / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.on_event("startup")
def startup():
    db.init()
    db.purge_old()

    def warm():  # load the embedder (and the local model if no cloud keys) so the first question is fast
        try:
            rag.retriever().search("warm up")
            if not rag._use_cloud():
                rag._chat(messages=[{"role": "user", "content": "hi"}], options={"num_predict": 1})
        except Exception as e:
            print(f"[startup] warm-up skipped: {e}")
    import threading
    threading.Thread(target=warm, daemon=True).start()


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'")
    return resp


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


# ------------------------------------------------------------------ chat
class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None
    lang: str | None = Field(default=None, pattern="^(en|hi|mr)$")


@app.post("/api/chat")
def chat(body: ChatIn, request: Request):
    ip = request.client.host if request.client else "?"
    turn = rag.prepare(body.session_id, body.message, body.lang, ip)

    def gen():
        for ev in rag.stream(turn):
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/history/{session_id}")
def history(session_id: str):
    return [{"role": m["role"], "content": m["content"], "id": m["id"]} for m in db.history(session_id)]


@app.delete("/api/session/{session_id}")
def forget(session_id: str):
    """Right to be forgotten: deletes the whole conversation and its memory."""
    db.delete_session(session_id)
    return {"deleted": True}


class FeedbackIn(BaseModel):
    message_id: int
    helpful: bool


@app.post("/api/feedback")
def feedback(body: FeedbackIn):
    db.add_feedback(body.message_id, body.helpful)
    return {"ok": True}


# ------------------------------------------------------------------ prices & calculator
@app.get("/api/prices")
def prices():
    return load_prices()


class EstimateIn(BaseModel):
    items: dict[str, float]

    @field_validator("items")
    @classmethod
    def check(cls, v):
        for k, q in v.items():
            if not by_id(k):
                raise ValueError(f"unknown category {k}")
            if q < 0 or q > 10000:
                raise ValueError("quantity out of range")
        return v


@app.post("/api/estimate")
def api_estimate(body: EstimateIn):
    return estimate(body.items)


# ------------------------------------------------------------------ pickups
class PickupIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    area: str = Field(min_length=2, max_length=160)
    phone: str | None = Field(default=None, max_length=20)
    preferred_day: str | None = Field(default=None, max_length=30)
    items: dict[str, float]

    @field_validator("phone")
    @classmethod
    def phone_ok(cls, v):
        if v and not re.fullmatch(r"\+?[0-9 -]{10,15}", v):
            raise ValueError("invalid phone number")
        return v or None


@app.post("/api/pickup")
def pickup(body: PickupIn):
    est = EstimateIn(items=body.items)  # validates categories
    result = estimate(est.items)
    total_kg = sum(l["qty"] for l in result["lines"] if l["unit"] == "kg")
    if total_kg < 5:
        raise HTTPException(400, "Doorstep pickup needs at least 5 kg of sorted dry waste. "
                                 "Bring smaller amounts to the lane collection point (Tue & Sat, 8-11 am).")
    area, _ = redact_pii(body.area)  # free text: never store stray PII here
    ref = db.add_pickup(body.name.strip(), area, body.phone, body.preferred_day, body.items, result["total"])
    return {"ref": ref, "estimate": result}


@app.get("/api/categories")
def cats():
    return [{"id": c["id"], "names": c["names"], "unit": c["unit"]} for c in categories()]


@app.get("/api/health")
def health():
    import ollama
    from .config import CHAT_MODEL, EMBED_MODEL, OLLAMA_HOST
    try:
        names = [m["model"] for m in ollama.Client(host=OLLAMA_HOST, timeout=5).list()["models"]]
    except Exception as e:
        names = [f"ollama unreachable: {e}"]
    return {"chat_model": CHAT_MODEL, "active_model": rag.active_model(), "chat_model_ready": any(n.startswith(CHAT_MODEL) for n in names),
            "embed_model_ready": any(n.startswith(EMBED_MODEL) for n in names),
            "kb_chunks": len(rag.retriever().docs), "llm_mode": "cloud+local" if rag._use_cloud() else "local",
            "cloud": rag.cloud.pool().status()}
