"""Persistent application state: sessions, notes, reviews, uploads, jobs, audit.

One SQLite file. Pipeline artifacts are never written here and never modified.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from replay.server.schemas import SessionState, merge_state

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY, match_id TEXT NOT NULL, title TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'active', interface TEXT NOT NULL,
  state TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_recent ON sessions (status, updated_at DESC);
CREATE TABLE IF NOT EXISTS annotations (
  id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  match_id TEXT NOT NULL, timestamp_ms INTEGER NOT NULL, track_id INTEGER,
  event_id TEXT, text TEXT NOT NULL, author TEXT NOT NULL,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
  match_id TEXT NOT NULL, event_id TEXT NOT NULL, verdict TEXT NOT NULL,
  note TEXT NOT NULL, author TEXT NOT NULL, updated_at TEXT NOT NULL,
  PRIMARY KEY (match_id, event_id)
);
CREATE TABLE IF NOT EXISTS uploads (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, team TEXT, competition TEXT,
  file_name TEXT NOT NULL, size_bytes INTEGER NOT NULL, created_at TEXT NOT NULL,
  metadata TEXT
);
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, match_id TEXT NOT NULL, status TEXT NOT NULL,
  steps TEXT NOT NULL, error TEXT, attempt INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS workspace (
  key TEXT PRIMARY KEY, value TEXT NOT NULL, version INTEGER NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, kind TEXT NOT NULL,
  summary TEXT NOT NULL, ref TEXT
);
"""


class NotFound(LookupError):
    """The record does not exist."""


class Conflict(RuntimeError):
    """The record changed since the client read it. `current` is what is stored now."""

    def __init__(self, current: Dict[str, Any]):
        super().__init__("version conflict")
        self.current = current


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Store:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        found = self._db.execute("PRAGMA user_version").fetchone()[0]
        if found > SCHEMA_VERSION:
            raise RuntimeError(
                f"{self.path} was written by a newer RE:PLAY (schema {found}, this build knows {SCHEMA_VERSION})"
            )
        self._db.executescript(_SCHEMA)
        self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def _all(self, sql: str, args: tuple = ()) -> List[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def _one(self, sql: str, args: tuple = ()) -> Optional[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchone()

    @staticmethod
    def _log(db: sqlite3.Connection, kind: str, summary: str, ref: Optional[str]) -> None:
        db.execute("INSERT INTO audit (at, kind, summary, ref) VALUES (?,?,?,?)", (now(), kind, summary, ref))

    # -- sessions -----------------------------------------------------------
    @staticmethod
    def _session(row: sqlite3.Row) -> Dict[str, Any]:
        data = dict(row)
        data["state"] = json.loads(data["state"])
        return data

    def create_session(self, match_id: str, title: str, interface: str) -> Dict[str, Any]:
        sid, stamp = new_id("ses"), now()
        with self._write() as db:
            db.execute(
                "INSERT INTO sessions VALUES (?,?,?,?,?,?,1,?,?)",
                (sid, match_id, title, "active", interface, json.dumps(SessionState().model_dump()), stamp, stamp),
            )
            self._log(db, "session.created", f"Session started: {title}", sid)
        return self.get_session(sid)

    def get_session(self, sid: str) -> Dict[str, Any]:
        row = self._one("SELECT * FROM sessions WHERE id = ?", (sid,))
        if row is None:
            raise NotFound(f"session {sid}")
        return self._session(row)

    def list_sessions(self, status: Optional[str] = None, match_id: Optional[str] = None) -> List[Dict[str, Any]]:
        clauses, args = [], []
        for column, value in (("status", status), ("match_id", match_id)):
            if value:
                clauses.append(f"s.{column} = ?")
                args.append(value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._all(
            f"""SELECT s.*, (SELECT COUNT(*) FROM annotations a WHERE a.session_id = s.id) AS note_count
                FROM sessions s {where} ORDER BY s.updated_at DESC LIMIT 200""",
            tuple(args),
        )
        return [self._session(row) for row in rows]

    def patch_session(self, sid: str, version: int, changes: Dict[str, Any]) -> Dict[str, Any]:
        with self._write() as db:
            row = db.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
            if row is None:
                raise NotFound(f"session {sid}")
            current = self._session(row)
            if current["version"] != version:
                raise Conflict(current)
            state = current["state"]
            if changes.get("match_id") and changes["match_id"] != current["match_id"]:
                state = SessionState(camera=state["camera"]).model_dump()
            if changes.get("state"):
                state = merge_state(state, changes["state"])
            fields = {key: changes.get(key) or current[key] for key in ("title", "status", "match_id", "interface")}
            db.execute(
                """UPDATE sessions SET title=?, status=?, match_id=?, interface=?, state=?,
                   version=version+1, updated_at=? WHERE id=?""",
                (fields["title"], fields["status"], fields["match_id"], fields["interface"], json.dumps(state), now(), sid),
            )
            if fields["status"] != current["status"]:
                verb = "archived" if fields["status"] == "archived" else "reopened"
                self._log(db, f"session.{verb}", f"Session {verb}: {fields['title']}", sid)
        return self.get_session(sid)

    def delete_session(self, sid: str) -> None:
        with self._write() as db:
            row = db.execute("SELECT title FROM sessions WHERE id = ?", (sid,)).fetchone()
            if row is None:
                raise NotFound(f"session {sid}")
            db.execute("DELETE FROM sessions WHERE id = ?", (sid,))
            self._log(db, "session.deleted", f"Session deleted: {row['title']}", sid)

    # -- notes --------------------------------------------------------------
    def list_annotations(self, sid: str) -> List[Dict[str, Any]]:
        self.get_session(sid)
        return [dict(r) for r in self._all(
            "SELECT * FROM annotations WHERE session_id = ? ORDER BY timestamp_ms, created_at", (sid,))]

    def add_annotation(self, sid: str, data: Dict[str, Any]) -> Dict[str, Any]:
        session, aid, stamp = self.get_session(sid), new_id("note"), now()
        with self._write() as db:
            db.execute(
                "INSERT INTO annotations VALUES (?,?,?,?,?,?,?,?,?,?)",
                (aid, sid, session["match_id"], data["timestamp_ms"], data.get("track_id"), data.get("event_id"),
                 data["text"], data["author"], stamp, stamp),
            )
            self._log(db, "note.added", f"Note at {data['timestamp_ms'] / 1000:.2f} s in {session['title']}", aid)
        return dict(self._one("SELECT * FROM annotations WHERE id = ?", (aid,)))

    def edit_annotation(self, sid: str, aid: str, text: str) -> Dict[str, Any]:
        with self._write() as db:
            done = db.execute("UPDATE annotations SET text=?, updated_at=? WHERE id=? AND session_id=?",
                              (text.strip(), now(), aid, sid)).rowcount
            if not done:
                raise NotFound(f"note {aid}")
        return dict(self._one("SELECT * FROM annotations WHERE id = ?", (aid,)))

    def delete_annotation(self, sid: str, aid: str) -> None:
        with self._write() as db:
            if not db.execute("DELETE FROM annotations WHERE id=? AND session_id=?", (aid, sid)).rowcount:
                raise NotFound(f"note {aid}")
            self._log(db, "note.deleted", "Note deleted", aid)

    # -- coach verdicts -----------------------------------------------------
    def reviews(self, match_id: str) -> Dict[str, Dict[str, Any]]:
        return {r["event_id"]: dict(r) for r in self._all("SELECT * FROM reviews WHERE match_id = ?", (match_id,))}

    def put_review(self, match_id: str, event_id: str, verdict: str, note: str, author: str) -> Dict[str, Any]:
        with self._write() as db:
            db.execute(
                """INSERT INTO reviews VALUES (?,?,?,?,?,?) ON CONFLICT (match_id, event_id) DO UPDATE SET
                   verdict=excluded.verdict, note=excluded.note, author=excluded.author, updated_at=excluded.updated_at""",
                (match_id, event_id, verdict, note, author, now()),
            )
            self._log(db, f"review.{verdict}", f"{event_id} marked {verdict.replace('_', ' ')} by {author}", event_id)
        return self.reviews(match_id)[event_id]

    def delete_review(self, match_id: str, event_id: str) -> None:
        with self._write() as db:
            if not db.execute("DELETE FROM reviews WHERE match_id=? AND event_id=?", (match_id, event_id)).rowcount:
                raise NotFound(f"review {event_id}")
            self._log(db, "review.cleared", f"{event_id} is a candidate again", event_id)

    # -- uploads ------------------------------------------------------------
    @staticmethod
    def _upload(row: sqlite3.Row) -> Dict[str, Any]:
        data = dict(row)
        data["metadata"] = json.loads(data["metadata"]) if data["metadata"] else None
        return data

    def add_upload(self, mid: str, title: str, team: Optional[str], competition: Optional[str],
                   file_name: str, size: int) -> Dict[str, Any]:
        with self._write() as db:
            db.execute("INSERT INTO uploads VALUES (?,?,?,?,?,?,?,NULL)",
                       (mid, title, team, competition, file_name, size, now()))
            self._log(db, "match.uploaded", f"Match uploaded: {title}", mid)
        return self.get_upload(mid)

    def get_upload(self, mid: str) -> Dict[str, Any]:
        row = self._one("SELECT * FROM uploads WHERE id = ?", (mid,))
        if row is None:
            raise NotFound(f"match {mid}")
        return self._upload(row)

    def list_uploads(self) -> List[Dict[str, Any]]:
        return [self._upload(r) for r in self._all("SELECT * FROM uploads ORDER BY created_at DESC")]

    def update_upload(self, mid: str, **fields: Any) -> Dict[str, Any]:
        allowed = {"title", "team", "competition", "metadata"}
        fields = {k: (json.dumps(v) if k == "metadata" else v) for k, v in fields.items() if k in allowed}
        self.get_upload(mid)
        if fields:
            with self._write() as db:
                db.execute(f"UPDATE uploads SET {', '.join(f'{k}=?' for k in fields)} WHERE id=?",
                           (*fields.values(), mid))
        return self.get_upload(mid)

    def delete_upload(self, mid: str) -> None:
        title = self.get_upload(mid)["title"]
        with self._write() as db:
            for table, column in (("sessions", "match_id"), ("reviews", "match_id"), ("jobs", "match_id"), ("uploads", "id")):
                db.execute(f"DELETE FROM {table} WHERE {column} = ?", (mid,))
            self._log(db, "match.deleted", f"Match deleted: {title}", mid)

    # -- jobs ---------------------------------------------------------------
    @staticmethod
    def _job(row: sqlite3.Row) -> Dict[str, Any]:
        data = dict(row)
        data["steps"] = json.loads(data["steps"])
        done = sum(step["status"] in ("done", "blocked", "skipped") for step in data["steps"])
        data["progress"] = {"finished_steps": done, "total_steps": len(data["steps"])}
        return data

    def create_job(self, match_id: str, steps: List[Dict[str, Any]]) -> Dict[str, Any]:
        jid, stamp = new_id("job"), now()
        with self._write() as db:
            db.execute("INSERT INTO jobs VALUES (?,?,?,?,NULL,1,?,?)",
                       (jid, match_id, "queued", json.dumps(steps), stamp, stamp))
        return self.get_job(jid)

    def get_job(self, jid: str) -> Dict[str, Any]:
        row = self._one("SELECT * FROM jobs WHERE id = ?", (jid,))
        if row is None:
            raise NotFound(f"job {jid}")
        return self._job(row)

    def list_jobs(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        if status:
            return [self._job(r) for r in self._all("SELECT * FROM jobs WHERE status=? ORDER BY created_at DESC", (status,))]
        return [self._job(r) for r in self._all("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 200")]

    def job_for_match(self, match_id: str) -> Optional[Dict[str, Any]]:
        row = self._one("SELECT * FROM jobs WHERE match_id=? ORDER BY created_at DESC LIMIT 1", (match_id,))
        return self._job(row) if row else None

    def update_job(self, jid: str, *, status: Optional[str] = None, steps: Optional[List[Dict[str, Any]]] = None,
                   error: Optional[str] = None, attempt: Optional[int] = None, log: Optional[str] = None) -> Dict[str, Any]:
        job = self.get_job(jid)
        with self._write() as db:
            db.execute("UPDATE jobs SET status=?, steps=?, error=?, attempt=?, updated_at=? WHERE id=?",
                       (status or job["status"], json.dumps(steps if steps is not None else job["steps"]),
                        error, attempt or job["attempt"], now(), jid))
            if log:
                self._log(db, f"job.{status or job['status']}", log, jid)
        return self.get_job(jid)

    # -- shared workspace documents ----------------------------------------
    def get_workspace(self, key: str) -> Dict[str, Any]:
        row = self._one("SELECT * FROM workspace WHERE key = ?", (key,))
        if row is None:
            return {"key": key, "value": None, "version": 0, "updated_at": None}
        return {**dict(row), "value": json.loads(row["value"])}

    def put_workspace(self, key: str, version: int, value: Dict[str, Any]) -> Dict[str, Any]:
        with self._write() as db:
            current = self.get_workspace(key)
            if current["version"] != version:
                raise Conflict(current)
            db.execute(
                """INSERT INTO workspace VALUES (?,?,1,?) ON CONFLICT (key) DO UPDATE SET
                   value=excluded.value, version=workspace.version+1, updated_at=excluded.updated_at""",
                (key, json.dumps(value), now()),
            )
        return self.get_workspace(key)

    def audit(self, limit: int = 200) -> List[Dict[str, Any]]:
        return [dict(r) for r in self._all("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,))]
