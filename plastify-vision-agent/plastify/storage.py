"""SQLite persistence: observations (every sample), incidents (open problems), notifications."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    status TEXT NOT NULL,
    severity INTEGER NOT NULL,
    source TEXT NOT NULL,              -- fused | yolo_only | skipped
    yolo_json TEXT,
    vlm_json TEXT,
    quality_json TEXT,
    snapshot TEXT,
    needs_review INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_obs_cam_ts ON observations(camera_id, ts);
CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id TEXT NOT NULL,
    opened_ts TEXT NOT NULL,
    closed_ts TEXT,
    status TEXT NOT NULL,              -- OPEN | ESCALATED | CLOSED
    peak_severity INTEGER NOT NULL,
    last_notified_ts TEXT,
    report TEXT,
    closed_by_observation INTEGER
);
CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_id INTEGER,
    ts TEXT NOT NULL,
    channel TEXT NOT NULL,
    recipient TEXT,
    ok INTEGER NOT NULL,
    detail TEXT
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.db_path, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        try:
            yield c
            c.commit()
        finally:
            c.close()

    # observations -----------------------------------------------------
    def add_observation(self, **o) -> int:
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO observations(camera_id, ts, status, severity, source, yolo_json, vlm_json,"
                " quality_json, snapshot, needs_review) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (o["camera_id"], o.get("ts") or now_iso(), o["status"], o["severity"], o["source"],
                 json.dumps(o.get("yolo")), json.dumps(o.get("vlm")), json.dumps(o.get("quality")),
                 o.get("snapshot"), int(o.get("needs_review", False))),
            )
            return cur.lastrowid

    def recent_observations(self, camera_id: str, n: int = 10) -> list[dict]:
        with self.conn() as c:
            rows = c.execute("SELECT * FROM observations WHERE camera_id=? AND source!='skipped' "
                             "ORDER BY id DESC LIMIT ?", (camera_id, n)).fetchall()
        return [dict(r) for r in rows]

    # incidents --------------------------------------------------------
    def open_incident(self, camera_id: str) -> dict | None:
        with self.conn() as c:
            r = c.execute("SELECT * FROM incidents WHERE camera_id=? AND status!='CLOSED' "
                          "ORDER BY id DESC LIMIT 1", (camera_id,)).fetchone()
        return dict(r) if r else None

    def create_incident(self, camera_id: str, severity: int) -> int:
        with self.conn() as c:
            return c.execute("INSERT INTO incidents(camera_id, opened_ts, status, peak_severity) "
                             "VALUES (?,?, 'OPEN', ?)", (camera_id, now_iso(), severity)).lastrowid

    def update_incident(self, incident_id: int, **fields):
        if not fields:
            return
        keys = ", ".join(f"{k}=?" for k in fields)
        with self.conn() as c:
            c.execute(f"UPDATE incidents SET {keys} WHERE id=?", (*fields.values(), incident_id))

    def list_incidents(self, limit: int = 100) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM incidents ORDER BY id DESC LIMIT ?", (limit,))]

    def list_observations(self, limit: int = 100) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM observations ORDER BY id DESC LIMIT ?", (limit,))]

    def log_notification(self, incident_id, channel, recipient, ok, detail=""):
        with self.conn() as c:
            c.execute("INSERT INTO notifications(incident_id, ts, channel, recipient, ok, detail) "
                      "VALUES (?,?,?,?,?,?)", (incident_id, now_iso(), channel, recipient, int(ok), detail[:2000]))

    def list_notifications(self, limit: int = 100) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM notifications ORDER BY id DESC LIMIT ?", (limit,))]

    # housekeeping -----------------------------------------------------
    def purge_old_snapshots(self, snapshots_dir: Path, days: int) -> int:
        cutoff = time.time() - days * 86400
        n = 0
        for f in snapshots_dir.glob("*.jpg"):
            if f.stat().st_mtime < cutoff:
                f.unlink(missing_ok=True)
                n += 1
        return n


def minutes_since(iso: str | None) -> float:
    if not iso:
        return float("inf")
    return (datetime.now(timezone.utc) - datetime.fromisoformat(iso)) / timedelta(minutes=1)
