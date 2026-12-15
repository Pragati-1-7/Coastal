"""SQLite storage: chat sessions + messages (conversation memory), rolling summaries,
pickup requests and feedback. Only PII-redacted chat text is stored."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from .config import DB_PATH, SESSION_RETENTION_DAYS

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created TEXT NOT NULL,
    updated TEXT NOT NULL,
    language TEXT,
    summary TEXT DEFAULT '',
    summarized_upto INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    ts TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    meta TEXT
);
CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS pickups (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ref TEXT UNIQUE NOT NULL,
    ts TEXT NOT NULL,
    name TEXT NOT NULL,
    area TEXT NOT NULL,
    phone TEXT,
    preferred_day TEXT,
    items TEXT NOT NULL,
    estimate REAL,
    status TEXT DEFAULT 'REQUESTED'
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER,
    ts TEXT NOT NULL,
    helpful INTEGER NOT NULL
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA foreign_keys=ON")
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init():
    with conn() as c:
        c.executescript(SCHEMA)


def ensure_session(session_id: str | None) -> str:
    try:
        sid = str(uuid.UUID(session_id)) if session_id else None
    except ValueError:
        sid = None
    sid = sid or str(uuid.uuid4())
    with conn() as c:
        c.execute("INSERT OR IGNORE INTO sessions(id, created, updated) VALUES (?,?,?)", (sid, now(), now()))
    return sid


def add_message(session_id: str, role: str, content: str, meta: dict | None = None) -> int:
    with conn() as c:
        c.execute("UPDATE sessions SET updated=? WHERE id=?", (now(), session_id))
        return c.execute("INSERT INTO messages(session_id, ts, role, content, meta) VALUES (?,?,?,?,?)",
                         (session_id, now(), role, content, json.dumps(meta or {}, ensure_ascii=False))).lastrowid


def get_session(session_id: str) -> dict:
    with conn() as c:
        r = c.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
    return dict(r) if r else {}


def history(session_id: str) -> list[dict]:
    with conn() as c:
        rows = c.execute("SELECT id, role, content, ts FROM messages WHERE session_id=? ORDER BY id",
                         (session_id,)).fetchall()
    return [dict(r) for r in rows]


def set_summary(session_id: str, summary: str, upto_id: int):
    with conn() as c:
        c.execute("UPDATE sessions SET summary=?, summarized_upto=? WHERE id=?", (summary, upto_id, session_id))


def set_language(session_id: str, lang: str):
    with conn() as c:
        c.execute("UPDATE sessions SET language=? WHERE id=?", (lang, session_id))


def delete_session(session_id: str):
    with conn() as c:
        c.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        c.execute("DELETE FROM sessions WHERE id=?", (session_id,))


def purge_old():
    cutoff = (datetime.now(timezone.utc) - timedelta(days=SESSION_RETENTION_DAYS)).isoformat()
    with conn() as c:
        old = [r[0] for r in c.execute("SELECT id FROM sessions WHERE updated < ?", (cutoff,))]
        for sid in old:
            c.execute("DELETE FROM messages WHERE session_id=?", (sid,))
            c.execute("DELETE FROM sessions WHERE id=?", (sid,))
    return len(old)


def add_pickup(name, area, phone, preferred_day, items, estimate) -> str:
    ref = "PP-" + uuid.uuid4().hex[:6].upper()
    with conn() as c:
        c.execute("INSERT INTO pickups(ref, ts, name, area, phone, preferred_day, items, estimate) "
                  "VALUES (?,?,?,?,?,?,?,?)",
                  (ref, now(), name, area, phone, preferred_day, json.dumps(items), estimate))
    return ref


def list_pickups(limit=200) -> list[dict]:
    with conn() as c:
        return [dict(r) for r in c.execute("SELECT * FROM pickups ORDER BY id DESC LIMIT ?", (limit,))]


def add_feedback(message_id: int, helpful: bool):
    with conn() as c:
        c.execute("INSERT INTO feedback(message_id, ts, helpful) VALUES (?,?,?)", (message_id, now(), int(helpful)))
