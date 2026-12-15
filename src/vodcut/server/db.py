"""SQLite (WAL) repository for jobs, candidates and renders.

A single connection guarded by a lock: every query is tiny (sub-millisecond), so it is safe
to call from the event loop and from worker threads alike.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from vodcut.models import (
    CandidateStatus,
    DetectedCandidate,
    JobCreate,
    JobStatus,
    RenderStatus,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id              TEXT PRIMARY KEY,
    source_name     TEXT NOT NULL,
    duration_sec    REAL NOT NULL,
    width           INTEGER NOT NULL,
    height          INTEGER NOT NULL,
    fps             REAL NOT NULL,
    status          TEXT NOT NULL,
    whisper_prompt  TEXT NOT NULL DEFAULT '',
    proxy_path      TEXT,
    chat_path       TEXT,
    auto_curate_json TEXT,
    curate_status   TEXT NOT NULL DEFAULT 'none',
    curate_info_json TEXT,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL,
    error           TEXT
);
CREATE TABLE IF NOT EXISTS candidates (
    job_id              TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    id                  TEXT NOT NULL,
    rank                INTEGER NOT NULL,
    vod_start_sec       REAL NOT NULL,
    vod_end_sec         REAL NOT NULL,
    slice_start_sec     REAL NOT NULL,
    slice_end_sec       REAL NOT NULL,
    slice_duration_sec  REAL,
    score               REAL NOT NULL,
    reason              TEXT NOT NULL,
    signals_json        TEXT NOT NULL,
    vod_peak_sec        REAL,
    slice_path          TEXT,
    transcript_text     TEXT,
    words_json          TEXT,
    status              TEXT NOT NULL,
    error               TEXT,
    PRIMARY KEY (job_id, id)
);
CREATE TABLE IF NOT EXISTS renders (
    id              TEXT PRIMARY KEY,
    job_id          TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    candidate_id    TEXT NOT NULL,
    clip_start_sec  REAL NOT NULL,
    clip_end_sec    REAL NOT NULL,
    title           TEXT NOT NULL DEFAULT '',
    config_json     TEXT NOT NULL,
    status          TEXT NOT NULL,
    output_path     TEXT,
    output_duration_sec REAL,
    s3_url          TEXT,
    source          TEXT NOT NULL DEFAULT 'manual',
    error           TEXT,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_renders_job ON renders(job_id);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at);
"""

_JSON_COLS = {"signals_json", "words_json", "config_json", "auto_curate_json", "curate_info_json"}


def new_id(n: int = 10) -> str:
    return uuid.uuid4().hex[:n]


def _row(r: sqlite3.Row | None) -> dict[str, Any] | None:
    if r is None:
        return None
    d = dict(r)
    for k in list(d):
        if k in _JSON_COLS:
            d[k.removesuffix("_json")] = json.loads(d.pop(k)) if d[k] else None
    return d


class Repository:
    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            self._migrate()

    def _migrate(self) -> None:
        """Additive, idempotent column migrations for databases created by older versions."""
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(candidates)")}
        if "vod_peak_sec" not in cols:
            self._conn.execute("ALTER TABLE candidates ADD COLUMN vod_peak_sec REAL")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- low level ----------------------------------------------------------------------
    def _exec(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def _one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        with self._lock:
            return _row(self._conn.execute(sql, params).fetchone())

    def _all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [_row(r) for r in self._conn.execute(sql, params).fetchall()]  # type: ignore[misc]

    @staticmethod
    def _encode(fields: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for k, v in fields.items():
            if k + "_json" in _JSON_COLS:
                out[k + "_json"] = None if v is None else json.dumps(v)
            else:
                out[k] = v.value if hasattr(v, "value") else v
        return out

    def _update(
        self, table: str, where: str, params: Sequence[Any], fields: dict[str, Any]
    ) -> None:
        if not fields:
            return
        enc = self._encode(fields)
        if table != "candidates":
            enc["updated_at"] = time.time()
        sets = ", ".join(f"{k} = ?" for k in enc)
        self._exec(f"UPDATE {table} SET {sets} WHERE {where}", [*enc.values(), *params])

    # --- jobs ---------------------------------------------------------------------------
    def create_job(self, req: JobCreate) -> dict[str, Any]:
        now = time.time()
        jid = new_id(8)
        self._exec(
            "INSERT INTO jobs (id, source_name, duration_sec, width, height, fps, status, "
            "whisper_prompt, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                jid, req.source_name, req.duration_sec, req.width, req.height, req.fps,
                JobStatus.AWAITING_PROXY.value, req.whisper_prompt, now, now,
            ),
        )  # fmt: skip
        return self.get_job(jid)  # type: ignore[return-value]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM jobs WHERE id = ?", (job_id,))

    def list_jobs(self, limit: int = 10) -> list[dict[str, Any]]:
        return self._all(
            "SELECT j.*, "
            "(SELECT COUNT(*) FROM candidates c WHERE c.job_id = j.id) AS candidate_count, "
            "(SELECT COUNT(*) FROM renders r WHERE r.job_id = j.id AND r.status = 'done') "
            "AS rendered_count "
            "FROM jobs j ORDER BY j.created_at DESC LIMIT ?",
            (limit,),
        )

    def update_job(self, job_id: str, **fields: Any) -> None:
        self._update("jobs", "id = ?", (job_id,), fields)

    def delete_job(self, job_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM renders WHERE job_id = ?", (job_id,))
            self._conn.execute("DELETE FROM candidates WHERE job_id = ?", (job_id,))
            self._conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))

    def jobs_created_before(self, cutoff: float) -> list[dict[str, Any]]:
        return self._all(
            "SELECT * FROM jobs WHERE created_at < ? AND status != ?",
            (cutoff, JobStatus.EXPIRED.value),
        )

    # --- candidates ---------------------------------------------------------------------
    def replace_candidates(self, job_id: str, cands: Iterable[DetectedCandidate]) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM candidates WHERE job_id = ?", (job_id,))
            for c in cands:
                self._conn.execute(
                    "INSERT INTO candidates (job_id, id, rank, vod_start_sec, vod_end_sec, "
                    "slice_start_sec, slice_end_sec, score, reason, signals_json, status, "
                    "vod_peak_sec) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        job_id, f"c{c.rank:02d}", c.rank, c.vod_start_sec, c.vod_end_sec,
                        c.slice_start_sec, c.slice_end_sec, c.score, c.reason,
                        json.dumps(c.signal_scores), CandidateStatus.AWAITING_SLICE.value,
                        c.vod_peak_sec,
                    ),
                )  # fmt: skip

    def get_candidate(self, job_id: str, cid: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM candidates WHERE job_id = ? AND id = ?", (job_id, cid))

    def list_candidates(self, job_id: str) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM candidates WHERE job_id = ? ORDER BY rank", (job_id,))

    def update_candidate(self, job_id: str, cid: str, **fields: Any) -> None:
        self._update("candidates", "job_id = ? AND id = ?", (job_id, cid), fields)

    def candidate_counts(self, job_id: str) -> dict[str, int]:
        rows = self._all(
            "SELECT status, COUNT(*) AS n FROM candidates WHERE job_id = ? GROUP BY status",
            (job_id,),
        )
        return {r["status"]: r["n"] for r in rows}

    def stuck_candidates(self) -> list[dict[str, Any]]:
        return self._all(
            "SELECT c.* FROM candidates c JOIN jobs j ON j.id = c.job_id "
            "WHERE c.status = ? AND c.slice_path IS NOT NULL AND j.status != ?",
            (CandidateStatus.TRANSCRIBING.value, JobStatus.EXPIRED.value),
        )

    # --- renders ------------------------------------------------------------------------
    def create_render(
        self,
        job_id: str,
        candidate_id: str,
        start: float,
        end: float,
        title: str,
        config: dict[str, Any],
        source: str = "manual",
    ) -> dict[str, Any]:
        now = time.time()
        rid = "r" + new_id(8)
        self._exec(
            "INSERT INTO renders (id, job_id, candidate_id, clip_start_sec, clip_end_sec, title, "
            "config_json, status, source, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                rid, job_id, candidate_id, start, end, title, json.dumps(config),
                RenderStatus.QUEUED.value, source, now, now,
            ),
        )  # fmt: skip
        return self.get_render(rid)  # type: ignore[return-value]

    def get_render(self, render_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM renders WHERE id = ?", (render_id,))

    def list_renders(self, job_id: str) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM renders WHERE job_id = ? ORDER BY created_at", (job_id,))

    def update_render(self, render_id: str, **fields: Any) -> None:
        self._update("renders", "id = ?", (render_id,), fields)

    def stuck_renders(self) -> list[dict[str, Any]]:
        return self._all(
            "SELECT * FROM renders WHERE status IN (?, ?) ORDER BY created_at",
            (RenderStatus.QUEUED.value, RenderStatus.RENDERING.value),
        )
