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
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id TEXT NOT NULL,
    incident_id INTEGER,
    observation_id INTEGER,
    party TEXT NOT NULL,               -- who must act: swm, storm_water_drains, pollution_board ...
    kind TEXT NOT NULL,
    priority TEXT NOT NULL,            -- P1 (now) | P2 (today) | P3 (this week)
    title TEXT NOT NULL,
    instructions TEXT,
    evidence TEXT,
    snapshot TEXT,
    status TEXT NOT NULL DEFAULT 'OPEN', -- OPEN | ACK | DONE | DISMISSED
    created_ts TEXT NOT NULL,
    updated_ts TEXT NOT NULL,
    last_seen_ts TEXT NOT NULL,
    seen_count INTEGER NOT NULL DEFAULT 1,
    note TEXT,
    payload TEXT                       -- verify tasks: the job to forward once a person confirms
);
CREATE INDEX IF NOT EXISTS idx_tasks_party ON tasks(party, status);
"""
TASK_ACTIVE = ("OPEN", "ACK")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        with self.conn() as c:
            c.executescript(SCHEMA)
            cols = {r[1] for r in c.execute("PRAGMA table_info(tasks)")}
            if "payload" not in cols:  # databases created before verify-first routing
                c.execute("ALTER TABLE tasks ADD COLUMN payload TEXT")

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

    # tasks (per responsible party) --------------------------------------
    def open_task(self, camera_id: str, party: str, kind: str) -> dict | None:
        with self.conn() as c:
            r = c.execute("SELECT * FROM tasks WHERE camera_id=? AND party=? AND kind=? AND status IN ('OPEN','ACK') "
                          "ORDER BY id DESC LIMIT 1", (camera_id, party, kind)).fetchone()
        return dict(r) if r else None

    def create_task(self, **t) -> int:
        ts = now_iso()
        with self.conn() as c:
            return c.execute(
                "INSERT INTO tasks(camera_id, incident_id, observation_id, party, kind, priority, title, instructions,"
                " evidence, snapshot, created_ts, updated_ts, last_seen_ts, payload) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (t["camera_id"], t.get("incident_id"), t.get("observation_id"), t["party"], t["kind"], t["priority"],
                 t["title"], t.get("instructions"), t.get("evidence"), t.get("snapshot"), ts, ts, ts,
                 json.dumps(t["payload"]) if t.get("payload") else None)).lastrowid

    def touch_task(self, task_id: int, **fields):
        """Same problem seen again: bump the counter and refresh evidence/snapshot."""
        sets = ", ".join(f"{k}=?" for k in fields)
        with self.conn() as c:
            c.execute(f"UPDATE tasks SET seen_count=seen_count+1, last_seen_ts=?{', ' + sets if sets else ''} WHERE id=?",
                      (now_iso(), *fields.values(), task_id))

    def get_task(self, task_id: int) -> dict | None:
        with self.conn() as c:
            r = c.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        return dict(r) if r else None

    def set_task_status(self, task_id: int, status: str, note: str | None = None) -> bool:
        with self.conn() as c:
            cur = c.execute("UPDATE tasks SET status=?, updated_ts=?, note=COALESCE(?, note) WHERE id=?",
                            (status, now_iso(), note, task_id))
            return cur.rowcount > 0

    def close_tasks(self, camera_id: str, kinds: set[str], note: str) -> int:
        q = ",".join("?" * len(kinds))
        with self.conn() as c:
            return c.execute(f"UPDATE tasks SET status='DONE', updated_ts=?, note=? WHERE camera_id=? AND kind IN ({q}) "
                             "AND status IN ('OPEN','ACK')", (now_iso(), note, camera_id, *kinds)).rowcount

    def list_tasks(self, party: str | None = None, active_only: bool = False, limit: int = 200) -> list[dict]:
        sql, args = "SELECT * FROM tasks WHERE 1=1", []
        if party:
            sql += " AND party=?"; args.append(party)
        if active_only:
            sql += " AND status IN ('OPEN','ACK')"
        sql += " ORDER BY CASE WHEN status IN ('OPEN','ACK') THEN 0 ELSE 1 END, priority, id DESC LIMIT ?"
        with self.conn() as c:
            return [dict(r) for r in c.execute(sql, (*args, limit))]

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
