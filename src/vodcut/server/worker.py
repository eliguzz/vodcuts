"""Async background worker: bounded pools for transcription, rendering and LLM curation.

* State lives in SQLite, so the in-memory ``asyncio.Queue`` is only a dispatch mechanism:
  on boot, :meth:`Worker.recover` re-enqueues anything left ``transcribing``/``queued``/
  ``rendering`` (idempotently — in-flight keys are de-duplicated).
* All CPU/subprocess work (faster-whisper, ffmpeg, Pillow, the blocking OpenAI client) runs in
  ``asyncio.to_thread`` so the API and MCP endpoints stay instantaneous.
* A lightweight GC loop deletes job directories older than ``VODCUT_TTL_HOURS``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vodcut.agent.auto_curator import AutoCurator, CurationResult
from vodcut.config import Settings
from vodcut.media.render import render_clip
from vodcut.media.transcribe import Transcriber, WhisperTranscriber, words_to_text
from vodcut.models import (
    DEFAULT_PILL_COLOR,
    CandidateStatus,
    CaptionStyle,
    JobStatus,
    RenderConfig,
    RenderRequest,
    RenderStatus,
)
from vodcut.server.db import Repository
from vodcut.server.service import ServiceError, build_briefs, candidate_words, plan_render
from vodcut.server.storage import S3Exporter, Storage, slugify

log = logging.getLogger("vodcut.worker")

TERMINAL_CANDIDATE = {
    CandidateStatus.TRANSCRIBED.value,
    CandidateStatus.SKIPPED.value,
    CandidateStatus.FAILED.value,
}


class Worker:
    def __init__(
        self,
        settings: Settings,
        repo: Repository,
        storage: Storage,
        transcriber: Transcriber | None = None,
        curator_factory: Callable[[], Any] | None = None,
        s3: S3Exporter | None = None,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.storage = storage
        self._transcriber = transcriber
        self._curator_factory = curator_factory or (lambda: AutoCurator(settings))
        self.s3 = s3 or S3Exporter(settings)
        self._q_transcribe: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
        self._q_render: asyncio.Queue[str] = asyncio.Queue()
        self._q_curate: asyncio.Queue[str] = asyncio.Queue()
        self._inflight: set[str] = set()
        self._tasks: list[asyncio.Task] = []
        self._loop: asyncio.AbstractEventLoop | None = None

    # --- lifecycle --------------------------------------------------------------------
    @property
    def transcriber(self) -> Transcriber:
        if self._transcriber is None:
            s = self.settings
            self._transcriber = WhisperTranscriber(
                s.whisper_model, s.whisper_device, s.whisper_compute_type, s.whisper_beam_size
            )
        return self._transcriber

    async def start(self, gc: bool = True) -> None:
        self._loop = asyncio.get_running_loop()
        for i in range(max(1, self.settings.max_transcribe_workers)):
            self._tasks.append(asyncio.create_task(self._transcribe_loop(), name=f"transcribe-{i}"))
        for i in range(max(1, self.settings.max_render_workers)):
            self._tasks.append(asyncio.create_task(self._render_loop(), name=f"render-{i}"))
        self._tasks.append(asyncio.create_task(self._curate_loop(), name="curate"))
        if gc and self.settings.ttl_hours > 0:
            self._tasks.append(asyncio.create_task(self._gc_loop(), name="gc"))

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        self._tasks.clear()

    async def wait_idle(self, timeout: float = 120.0) -> None:
        """Block until every queue is drained (tests / --wait helpers)."""

        async def _join() -> None:
            while True:
                await self._q_transcribe.join()
                await self._q_curate.join()
                await self._q_render.join()
                if (
                    self._q_transcribe.empty()
                    and self._q_curate.empty()
                    and self._q_render.empty()
                    and not self._inflight
                ):
                    return
                await asyncio.sleep(0.01)

        await asyncio.wait_for(_join(), timeout)

    # --- enqueue (idempotent) -------------------------------------------------------------
    def _claim(self, key: str) -> bool:
        if key in self._inflight:
            return False
        self._inflight.add(key)
        return True

    def enqueue_transcribe(self, job_id: str, cid: str) -> bool:
        if not self._claim(f"t:{job_id}:{cid}"):
            return False
        self._q_transcribe.put_nowait((job_id, cid))
        return True

    def enqueue_render(self, render_id: str) -> bool:
        if not self._claim(f"r:{render_id}"):
            return False
        self._q_render.put_nowait(render_id)
        return True

    def enqueue_curate(self, job_id: str) -> bool:
        if not self._claim(f"c:{job_id}"):
            return False
        self._q_curate.put_nowait(job_id)
        return True

    # --- recovery ---------------------------------------------------------------------
    async def recover(self) -> dict[str, int]:
        n_t = n_r = n_c = 0
        for c in self.repo.stuck_candidates():
            if c["slice_path"] and Path(c["slice_path"]).exists():
                n_t += self.enqueue_transcribe(c["job_id"], c["id"])
            else:
                self.repo.update_candidate(
                    c["job_id"],
                    c["id"],
                    status=CandidateStatus.FAILED,
                    error="slice file missing after restart",
                )
        for r in self.repo.stuck_renders():
            if r["status"] == RenderStatus.RENDERING.value:
                self.repo.update_render(r["id"], status=RenderStatus.QUEUED)
            n_r += self.enqueue_render(r["id"])
        for j in self.repo.list_jobs(limit=1000):
            if j["curate_status"] == "running":
                self.repo.update_job(j["id"], curate_status="pending")
                j["curate_status"] = "pending"
            if j["curate_status"] == "pending" and j["status"] == JobStatus.READY.value:
                n_c += self.enqueue_curate(j["id"])
            elif j["status"] != JobStatus.READY.value:
                # The last slice may have finished right before the shutdown.
                await self.refresh_job(j["id"])
        if n_t or n_r or n_c:
            log.info(
                "recovery: re-enqueued %d transcriptions, %d renders, %d curations", n_t, n_r, n_c
            )
        return {"transcriptions": n_t, "renders": n_r, "curations": n_c}

    # --- job state ----------------------------------------------------------------------
    async def refresh_job(self, job_id: str) -> None:
        """Promote a job to READY once every candidate is terminal; fire pending curation."""
        job = self.repo.get_job(job_id)
        if job is None or job["status"] in (JobStatus.EXPIRED.value, JobStatus.FAILED.value):
            return
        counts = self.repo.candidate_counts(job_id)
        if not counts or any(k not in TERMINAL_CANDIDATE for k in counts):
            return
        if job["status"] != JobStatus.READY.value:
            self.repo.update_job(job_id, status=JobStatus.READY)
        if job["curate_status"] == "pending":
            self.enqueue_curate(job_id)

    # --- loops --------------------------------------------------------------------------
    async def _transcribe_loop(self) -> None:
        while True:
            job_id, cid = await self._q_transcribe.get()
            try:
                await asyncio.to_thread(self._transcribe, job_id, cid)
            except Exception as exc:
                log.exception("transcription failed for %s/%s", job_id, cid)
                self.repo.update_candidate(
                    job_id, cid, status=CandidateStatus.FAILED, error=str(exc)[:2000]
                )
            finally:
                self._inflight.discard(f"t:{job_id}:{cid}")
                self._q_transcribe.task_done()
            await self.refresh_job(job_id)

    async def _render_loop(self) -> None:
        while True:
            rid = await self._q_render.get()
            try:
                await asyncio.to_thread(self._render, rid)
            except Exception as exc:
                log.exception("render %s failed", rid)
                self.repo.update_render(rid, status=RenderStatus.FAILED, error=str(exc)[-2000:])
            finally:
                self._inflight.discard(f"r:{rid}")
                self._q_render.task_done()

    async def _curate_loop(self) -> None:
        while True:
            job_id = await self._q_curate.get()
            try:
                await self._curate(job_id)
            except Exception as exc:
                log.exception("auto-curate failed for %s", job_id)
                self.repo.update_job(
                    job_id, curate_status="failed", curate_info={"error": str(exc)[:1000]}
                )
            finally:
                self._inflight.discard(f"c:{job_id}")
                self._q_curate.task_done()

    async def _gc_loop(self) -> None:
        while True:
            try:
                await self.gc_once()
            except Exception:
                log.exception("gc failed")
            await asyncio.sleep(self.settings.gc_interval_sec)

    # --- handlers (run in threads) --------------------------------------------------------
    def _transcribe(self, job_id: str, cid: str) -> None:
        cand = self.repo.get_candidate(job_id, cid)
        job = self.repo.get_job(job_id)
        if cand is None or job is None or not cand["slice_path"]:
            return
        if cand["status"] != CandidateStatus.TRANSCRIBING.value:
            return  # idempotent: already handled
        words = self.transcriber.transcribe(cand["slice_path"], job["whisper_prompt"] or None)
        self.repo.update_candidate(
            job_id,
            cid,
            words=[w.model_dump() for w in words],
            transcript_text=words_to_text(words),
            status=CandidateStatus.TRANSCRIBED,
            error=None,
        )

    def _render(self, rid: str) -> None:
        r = self.repo.get_render(rid)
        if r is None or r["status"] not in (
            RenderStatus.QUEUED.value,
            RenderStatus.RENDERING.value,
        ):
            return
        cand = self.repo.get_candidate(r["job_id"], r["candidate_id"])
        if cand is None or not cand["slice_path"]:
            raise RuntimeError("candidate slice missing")
        self.repo.update_render(rid, status=RenderStatus.RENDERING, error=None)
        out = self.storage.render_path(r["job_id"], rid)
        t0 = time.monotonic()
        res = render_clip(
            cand["slice_path"],
            out,
            candidate_words(cand),
            r["clip_start_sec"],
            r["clip_end_sec"],
            RenderConfig.model_validate(r["config"]),
            CaptionStyle(
                font_path=str(self.settings.font_path) if self.settings.font_path else None
            ),
        )
        s3_url = None
        if self.s3.enabled:
            try:
                s3_url = self.s3.upload(out, f"{r['job_id']}/{rid}_{slugify(r['title'])}.mp4")
            except Exception as exc:  # S3 is best-effort; local download still works
                log.warning("S3 export failed for %s: %s", rid, exc)
        self.repo.update_render(
            rid,
            status=RenderStatus.DONE,
            output_path=str(out),
            output_duration_sec=round(res.output_duration, 3),
            s3_url=s3_url,
        )
        log.info("render %s done in %.1fs (%d caption frames, %d unique)", rid,
                 time.monotonic() - t0, res.caption_frames, res.cache_misses)  # fmt: skip

    async def _curate(self, job_id: str) -> None:
        job = self.repo.get_job(job_id)
        if job is None or job["curate_status"] not in ("pending", "running"):
            return
        req = job.get("auto_curate") or {}
        n = int(req.get("clips", 10))
        allow_fx = bool(req.get("allow_voice_fx", False))
        pill = req.get("pill_color", DEFAULT_PILL_COLOR)
        self.repo.update_job(job_id, curate_status="running")
        briefs = build_briefs(self.repo, job_id)
        result: CurationResult = await asyncio.to_thread(
            lambda: self._curator_factory().curate(briefs, n, allow_fx)
        )
        render_ids = []
        for clip in result.clips:
            try:
                r = plan_render(
                    self.repo,
                    self.settings,
                    job_id,
                    RenderRequest(
                        candidate_id=clip.candidate_id,
                        start_sec=clip.start_sec,
                        end_sec=clip.end_sec,
                        title=clip.title,
                        pill_color=pill,
                        voice_fx=clip.voice_fx,
                    ),
                    source="auto",
                )
            except ServiceError as exc:
                result.errors.append(f"{clip.candidate_id}: {exc.message}")
                continue
            render_ids.append(r["id"])
            self.enqueue_render(r["id"])
        info = result.to_info() | {"render_ids": render_ids}
        self.repo.update_job(job_id, curate_status="done", curate_info=info)
        log.info("auto-curate %s: %d renders queued (%s)", job_id, len(render_ids), info)

    # --- GC -----------------------------------------------------------------------------
    async def gc_once(self, now: float | None = None) -> int:
        if self.settings.ttl_hours <= 0:
            return 0
        cutoff = (now or time.time()) - self.settings.ttl_hours * 3600
        n = 0
        for job in self.repo.jobs_created_before(cutoff):
            freed = await asyncio.to_thread(self.storage.delete_job, job["id"])
            self.repo.update_job(job["id"], status=JobStatus.EXPIRED, error="expired (TTL)")
            log.info("gc: expired job %s (%.1f MB freed)", job["id"], freed / 1e6)
            n += 1
        return n
