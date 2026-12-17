"""Request-side business logic shared by the REST API and the MCP tools.

Every method returns plain JSON-able dicts and raises :class:`ServiceError` with a short,
actionable message (never a traceback) so LLM agents can self-correct.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from vodcut.agent.auto_curator import CandidateBrief, fmt_ts
from vodcut.config import Settings
from vodcut.media.chunker import phrase_lines
from vodcut.media.detect import DetectParams, detect
from vodcut.media.ffmpeg import FFmpegError, probe
from vodcut.media.render import resolve_range
from vodcut.models import (
    DEFAULT_PILL_COLOR,
    AutoCurateRequest,
    CandidateStatus,
    ClipSpec,
    JobCreate,
    JobStatus,
    RenderConfig,
    RenderRequest,
    VoiceFxConfig,
    WordTimestamp,
)
from vodcut.server.db import Repository
from vodcut.server.storage import Storage

if TYPE_CHECKING:
    from vodcut.server.worker import Worker

MAX_BATCH = 15
SLICE_END_TOLERANCE = 0.5


class ServiceError(Exception):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


# ------------------------------------------------------------------------------------------
# Pure helpers (also used by the worker)
# ------------------------------------------------------------------------------------------
def candidate_words(cand: dict[str, Any]) -> list[WordTimestamp]:
    return [WordTimestamp.model_validate(w) for w in (cand.get("words") or [])]


def detector_window(cand: dict[str, Any]) -> tuple[float, float]:
    """The detector's core window, slice-relative."""
    s = cand["vod_start_sec"] - cand["slice_start_sec"]
    e = cand["vod_end_sec"] - cand["slice_start_sec"]
    dur = cand.get("slice_duration_sec") or (cand["slice_end_sec"] - cand["slice_start_sec"])
    return max(0.0, round(s, 2)), round(min(dur, max(e, s + 1.0)), 2)


def peak_in_slice(cand: dict[str, Any]) -> float | None:
    """Slice-relative time of the detector's strongest moment (usually the reaction)."""
    if cand.get("vod_peak_sec") is None:
        return None
    dur = cand.get("slice_duration_sec") or (cand["slice_end_sec"] - cand["slice_start_sec"])
    return round(min(dur, max(0.0, cand["vod_peak_sec"] - cand["slice_start_sec"])), 2)


def build_briefs(repo: Repository, job_id: str) -> list[CandidateBrief]:
    briefs = []
    for c in repo.list_candidates(job_id):
        if c["status"] != CandidateStatus.TRANSCRIBED.value:
            continue
        core = detector_window(c)
        briefs.append(
            CandidateBrief(
                candidate_id=c["id"],
                rank=c["rank"],
                score=c["score"],
                reason=c["reason"],
                vod_start_sec=c["vod_start_sec"],
                slice_duration_sec=c["slice_duration_sec"] or 0.0,
                core_start=core[0],
                core_end=core[1],
                lines=phrase_lines(candidate_words(c)),
                peak_sec=peak_in_slice(c),
            )
        )
    return briefs


def progress_hint(repo: Repository, job_id: str) -> str:
    counts = repo.candidate_counts(job_id)
    total = sum(counts.values())
    done = sum(
        counts.get(s.value, 0)
        for s in (CandidateStatus.TRANSCRIBED, CandidateStatus.SKIPPED, CandidateStatus.FAILED)
    )
    return f"{done}/{total} slices done"


def plan_render(
    repo: Repository,
    settings: Settings,
    job_id: str,
    req: RenderRequest,
    source: str = "manual",
) -> dict[str, Any]:
    """Validate a render request against the slice timebase and persist it as ``queued``."""
    job = repo.get_job(job_id)
    if job is None:
        raise ServiceError(f"Job {job_id} not found. Call list_jobs to see valid job ids.", 404)
    cand = repo.get_candidate(job_id, req.candidate_id)
    if cand is None:
        raise ServiceError(
            f"Candidate {req.candidate_id} not found in job {job_id}. "
            "Call list_candidates for valid ids (e.g. 'c01').",
            404,
        )
    status = cand["status"]
    if status in (CandidateStatus.AWAITING_SLICE.value, CandidateStatus.TRANSCRIBING.value):
        raise ServiceError(
            f"Candidate {req.candidate_id} is still {status.replace('_', ' ')} "
            f"({progress_hint(repo, job_id)}). Call get_job_status again shortly.",
            409,
        )
    if status != CandidateStatus.TRANSCRIBED.value:
        raise ServiceError(f"Candidate {req.candidate_id} is {status} and cannot be rendered.", 409)

    slice_dur = float(cand["slice_duration_sec"] or 0.0)
    for name, val in (("start_sec", req.start_sec), ("end_sec", req.end_sec)):
        if val is not None and val < 0:
            raise ServiceError(f"{name} must be >= 0 (slice-relative seconds).", 422)
    if (req.start_sec is not None and req.start_sec >= slice_dur) or (
        req.end_sec is not None and req.end_sec > slice_dur + SLICE_END_TOLERANCE
    ):
        raise ServiceError(
            f"start_sec/end_sec must be slice-relative (0.0 to {slice_dur:.1f}s), not absolute "
            f"VOD time. This slice starts at VOD {cand['slice_start_sec']:.1f}s.",
            422,
        )
    if req.start_sec is not None and req.end_sec is not None and req.end_sec <= req.start_sec:
        raise ServiceError("end_sec must be greater than start_sec.", 422)

    words = candidate_words(cand)
    core = detector_window(cand)
    start, end = resolve_range(words, slice_dur, req.start_sec, req.end_sec, core[0], core[1])
    fx = VoiceFxConfig(
        enabled=req.voice_fx,
        edge_mode=req.voice_fx_edge_mode or settings.voice_fx_edge_mode,
        edge_words=req.voice_fx_edge_words or settings.voice_fx_edge_words,
        pitch_semitones=(
            req.voice_fx_pitch_semitones
            if req.voice_fx_pitch_semitones is not None
            else settings.voice_fx_pitch_semitones
        ),
        speed_factor=req.voice_fx_speed or settings.voice_fx_speed,
    )
    cfg = RenderConfig(
        pill_color=req.pill_color,
        voice_fx=fx,
        overlay_fps=settings.overlay_fps,
        crf=settings.render_crf,
        preset=settings.render_preset,
        caption_center=settings.caption_center,
    )
    return repo.create_render(
        job_id, req.candidate_id, start, end, req.title.strip(), cfg.model_dump(), source
    )


def render_public(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "render_id": r["id"],
        "candidate_id": r["candidate_id"],
        "title": r["title"],
        "status": r["status"],
        "clip_start_sec": r["clip_start_sec"],
        "clip_end_sec": r["clip_end_sec"],
        "duration_sec": round(
            r["output_duration_sec"] or (r["clip_end_sec"] - r["clip_start_sec"]), 2
        ),
        "voice_fx": bool((r.get("config") or {}).get("voice_fx", {}).get("enabled")),
        "pill_color": (r.get("config") or {}).get("pill_color", DEFAULT_PILL_COLOR),
        "source": r.get("source", "manual"),
        "s3_url": r.get("s3_url"),
        "error": r.get("error"),
    }


# ------------------------------------------------------------------------------------------
# Service
# ------------------------------------------------------------------------------------------
class VodcutService:
    def __init__(
        self, settings: Settings, repo: Repository, storage: Storage, worker: Worker
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.storage = storage
        self.worker = worker

    # --- helpers ------------------------------------------------------------------------
    def _job(self, job_id: str) -> dict[str, Any]:
        job = self.repo.get_job(job_id)
        if job is None:
            raise ServiceError(f"Job {job_id} not found. Call list_jobs to see valid job ids.", 404)
        if job["status"] == JobStatus.EXPIRED.value:
            raise ServiceError(f"Job {job_id} has expired and its files were deleted.", 410)
        return job

    # --- ingest -------------------------------------------------------------------------
    def create_job(self, req: JobCreate) -> dict[str, Any]:
        job = self.repo.create_job(req)
        return {"job_id": job["id"], "status": job["status"]}

    async def ingest_proxy(
        self,
        job_id: str,
        proxy: BinaryIO,
        proxy_suffix: str = ".mkv",
        chat: BinaryIO | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        job = self._job(job_id)
        if job["status"] not in (JobStatus.AWAITING_PROXY.value, JobStatus.FAILED.value):
            raise ServiceError(f"Job {job_id} already has a proxy (status {job['status']}).", 409)
        suffix = proxy_suffix if proxy_suffix in (".mkv", ".mp4", ".webm") else ".mkv"
        proxy_path = self.storage.proxy_path(job_id, suffix)
        await asyncio.to_thread(_save, proxy, proxy_path, self.settings.max_upload_bytes)
        chat_path = None
        if chat is not None:
            chat_path = self.storage.chat_path(job_id)
            await asyncio.to_thread(_save, chat, chat_path, self.settings.max_upload_bytes)
        self.repo.update_job(
            job_id,
            status=JobStatus.DETECTING,
            proxy_path=str(proxy_path),
            chat_path=str(chat_path) if chat_path else None,
            error=None,
        )
        params = DetectParams(
            top_k=min(max(1, top_k or self.settings.top_k), 50),
            pre_roll_sec=self.settings.pre_roll_sec,
            slice_pad_before_sec=self.settings.slice_pad_before_sec,
            slice_pad_after_sec=self.settings.slice_pad_after_sec,
        )
        try:
            cands = await asyncio.to_thread(
                detect, proxy_path, job["duration_sec"], chat_path, params
            )
        except (FFmpegError, ValueError, OSError) as exc:
            self.repo.update_job(
                job_id, status=JobStatus.FAILED, error=f"detection failed: {exc}"[:2000]
            )
            raise ServiceError(f"Detection failed: {str(exc)[:300]}", 422) from exc
        self.repo.replace_candidates(job_id, cands)
        self.repo.update_job(job_id, status=JobStatus.AWAITING_SLICES if cands else JobStatus.READY)
        return {
            "job_id": job_id,
            "status": self.repo.get_job(job_id)["status"],  # type: ignore[index]
            "candidates": [
                {
                    "candidate_id": f"c{c.rank:02d}",
                    "rank": c.rank,
                    "score": c.score,
                    "reason": c.reason,
                    "vod_start_sec": c.vod_start_sec,
                    "vod_end_sec": c.vod_end_sec,
                    "vod_peak_sec": c.vod_peak_sec,
                    "slice_start_sec": c.slice_start_sec,
                    "slice_end_sec": c.slice_end_sec,
                }
                for c in cands
            ],
        }

    async def ingest_slice(
        self, job_id: str, cid: str, data: BinaryIO, actual_start_sec: float | None = None
    ) -> dict[str, Any]:
        self._job(job_id)
        cand = self.repo.get_candidate(job_id, cid)
        if cand is None:
            raise ServiceError(f"Candidate {cid} not found in job {job_id}.", 404)
        path = self.storage.slice_path(job_id, cid)
        await asyncio.to_thread(_save, data, path, self.settings.max_upload_bytes)
        try:
            info = await asyncio.to_thread(probe, path)
        except FFmpegError as exc:
            path.unlink(missing_ok=True)
            raise ServiceError(
                f"Uploaded slice is not a readable video: {str(exc)[:200]}", 422
            ) from exc
        start = cand["slice_start_sec"] if actual_start_sec is None else float(actual_start_sec)
        self.repo.update_candidate(
            job_id,
            cid,
            slice_path=str(path),
            slice_start_sec=round(start, 3),
            slice_end_sec=round(start + info.duration, 3),
            slice_duration_sec=round(info.duration, 3),
            status=CandidateStatus.TRANSCRIBING,
            error=None,
        )
        self.repo.update_job(job_id, status=JobStatus.TRANSCRIBING)
        self.worker.enqueue_transcribe(job_id, cid)
        return {"candidate_id": cid, "status": "transcribing", "slice_duration_sec": info.duration}

    async def skip_candidate(self, job_id: str, cid: str) -> dict[str, Any]:
        self._job(job_id)
        if self.repo.get_candidate(job_id, cid) is None:
            raise ServiceError(f"Candidate {cid} not found in job {job_id}.", 404)
        self.repo.update_candidate(job_id, cid, status=CandidateStatus.SKIPPED)
        await self.worker.refresh_job(job_id)
        return {"candidate_id": cid, "status": "skipped"}

    # --- views --------------------------------------------------------------------------
    def list_jobs(self, limit: int = 10) -> dict[str, Any]:
        rows = self.repo.list_jobs(max(1, min(limit, 100)))
        return {
            "jobs": [
                {
                    "job_id": r["id"],
                    "source_name": r["source_name"],
                    "status": r["status"],
                    "candidate_count": r["candidate_count"],
                    "rendered_count": r["rendered_count"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
        }

    def job_state(self, job_id: str) -> dict[str, Any]:
        """Full state for REST clients (CLI)."""
        job = self.repo.get_job(job_id)
        if job is None:
            raise ServiceError(f"Job {job_id} not found.", 404)
        cands = self.repo.list_candidates(job_id)
        renders = self.repo.list_renders(job_id)
        return {
            "job_id": job["id"],
            "source_name": job["source_name"],
            "status": job["status"],
            "duration_sec": job["duration_sec"],
            "width": job["width"],
            "height": job["height"],
            "fps": job["fps"],
            "error": job["error"],
            "created_at": job["created_at"],
            "curate_status": job["curate_status"],
            "curate_info": job.get("curate_info"),
            "candidates": [
                {
                    "candidate_id": c["id"],
                    "rank": c["rank"],
                    "score": c["score"],
                    "reason": c["reason"],
                    "status": c["status"],
                    "vod_start_sec": c["vod_start_sec"],
                    "vod_end_sec": c["vod_end_sec"],
                    "vod_peak_sec": c["vod_peak_sec"],
                    "slice_start_sec": c["slice_start_sec"],
                    "slice_end_sec": c["slice_end_sec"],
                    "slice_duration_sec": c["slice_duration_sec"],
                    "signal_scores": c.get("signals") or {},
                    "transcript_text": c["transcript_text"],
                    "error": c["error"],
                }
                for c in cands
            ],
            "renders": [render_public(r) for r in renders],
        }

    def job_status(self, job_id: str) -> dict[str, Any]:
        """Compact status for agents."""
        job = self._job(job_id)
        counts = self.repo.candidate_counts(job_id)
        renders = self.repo.list_renders(job_id)
        total = sum(counts.values())
        transcribed = counts.get(CandidateStatus.TRANSCRIBED.value, 0)
        status = job["status"]
        if status == JobStatus.READY.value:
            hint = "Ready. Call list_candidates, then render_batch with your picks."
        elif status in (JobStatus.TRANSCRIBING.value, JobStatus.AWAITING_SLICES.value):
            hint = (
                f"Transcribing ({progress_hint(self.repo, job_id)}). Call get_job_status again "
                "shortly; already-transcribed candidates can be listed and rendered now."
            )
        elif status == JobStatus.FAILED.value:
            hint = f"Job failed: {job['error']}"
        else:
            hint = "Waiting for the client to upload the proxy."
        rstat: dict[str, int] = {}
        for r in renders:
            rstat[r["status"]] = rstat.get(r["status"], 0) + 1
        return {
            "job_id": job_id,
            "source_name": job["source_name"],
            "status": status,
            "candidates": {
                "total": total,
                "transcribed": transcribed,
                "pending": counts.get(CandidateStatus.AWAITING_SLICE.value, 0)
                + counts.get(CandidateStatus.TRANSCRIBING.value, 0),
                "failed": counts.get(CandidateStatus.FAILED.value, 0),
            },
            "renders": [
                {
                    "render_id": r["id"],
                    "candidate_id": r["candidate_id"],
                    "title": r["title"],
                    "status": r["status"],
                    **({"error": r["error"][:200]} if r["error"] else {}),
                }
                for r in renders
            ],
            "render_counts": rstat,
            "auto_curate": job["curate_status"],
            "next_step": hint,
        }

    def list_candidates(
        self, job_id: str, min_score: float = 0.0, limit: int = 25
    ) -> dict[str, Any]:
        self._job(job_id)
        out = []
        for c in self.repo.list_candidates(job_id):
            if c["score"] < min_score:
                continue
            text = c["transcript_text"] or ""
            out.append(
                {
                    "candidate_id": c["id"],
                    "rank": c["rank"],
                    "score": round(c["score"], 3),
                    "reason": c["reason"],
                    "vod_timestamp_str": fmt_ts(c["vod_start_sec"]),
                    "slice_duration_sec": round(
                        c["slice_duration_sec"] or (c["slice_end_sec"] - c["slice_start_sec"]), 1
                    ),
                    "status": c["status"],
                    "transcript_text": text if len(text) <= 600 else text[:597] + "...",
                }
            )
            if len(out) >= max(1, min(limit, 50)):
                break
        return {"job_id": job_id, "count": len(out), "candidates": out}

    def candidate_words(self, job_id: str, cid: str, include_words: bool = False) -> dict[str, Any]:
        self._job(job_id)
        cand = self.repo.get_candidate(job_id, cid)
        if cand is None:
            raise ServiceError(f"Candidate {cid} not found in job {job_id}.", 404)
        if cand["status"] != CandidateStatus.TRANSCRIBED.value:
            raise ServiceError(
                f"Candidate {cid} is {cand['status'].replace('_', ' ')} "
                f"({progress_hint(self.repo, job_id)}). Call get_job_status again shortly.",
                409,
            )
        words = candidate_words(cand)
        lines = phrase_lines(words)
        core = detector_window(cand)
        suggested = resolve_range(words, cand["slice_duration_sec"], None, None, core[0], core[1])
        out = {
            "job_id": job_id,
            "candidate_id": cid,
            "slice_duration_sec": cand["slice_duration_sec"],
            "vod_slice_start_sec": cand["slice_start_sec"],
            "detector_window": list(core),
            "peak_sec": peak_in_slice(cand),
            "suggested_range": list(suggested),
            "note": (
                "Times are slice-relative seconds; use them directly as start_sec/end_sec. "
                "peak_sec is the reaction: start 8-20 s earlier so the lead-up is included."
            ),
            "lines": [
                {"n": i, "start": round(s, 2), "end": round(e, 2), "text": t}
                for i, (s, e, t) in enumerate(lines, 1)
            ],
        }
        if include_words:
            out["words"] = [w.model_dump() for w in words]
        return out

    # --- renders ------------------------------------------------------------------------
    def queue_render(
        self, job_id: str, req: RenderRequest, source: str = "manual"
    ) -> dict[str, Any]:
        self._job(job_id)
        r = plan_render(self.repo, self.settings, job_id, req, source)
        self.worker.enqueue_render(r["id"])
        return {
            "render_id": r["id"],
            "candidate_id": r["candidate_id"],
            "status": r["status"],
            "clip_start_sec": r["clip_start_sec"],
            "clip_end_sec": r["clip_end_sec"],
        }

    def queue_batch(
        self, job_id: str, clips: list[ClipSpec], source: str = "manual"
    ) -> dict[str, Any]:
        self._job(job_id)
        if not clips:
            raise ServiceError("clips must contain at least one ClipSpec.", 422)
        if len(clips) > MAX_BATCH:
            raise ServiceError(
                f"At most {MAX_BATCH} clips per render_batch call (got {len(clips)}).", 422
            )
        results = []
        for spec in clips:
            try:
                results.append(
                    self.queue_render(job_id, RenderRequest(**spec.model_dump()), source)
                )
            except ServiceError as exc:
                results.append(
                    {"candidate_id": spec.candidate_id, "status": "rejected", "error": exc.message}
                )
        return {"job_id": job_id, "renders": results}

    def list_renders(self, job_id: str) -> dict[str, Any]:
        self._job(job_id)
        return {
            "job_id": job_id,
            "renders": [render_public(r) for r in self.repo.list_renders(job_id)],
        }

    def render_file(self, job_id: str, render_id: str) -> tuple[Path, str]:
        r = self.repo.get_render(render_id)
        if r is None or r["job_id"] != job_id:
            raise ServiceError(f"Render {render_id} not found in job {job_id}.", 404)
        if r["status"] != "done" or not r["output_path"] or not Path(r["output_path"]).exists():
            raise ServiceError(f"Render {render_id} is {r['status']}, not downloadable yet.", 409)
        return Path(r["output_path"]), r["title"]

    # --- auto curate ----------------------------------------------------------------------
    async def request_auto_curate(self, job_id: str, req: AutoCurateRequest) -> dict[str, Any]:
        job = self._job(job_id)
        if job["curate_status"] in ("pending", "running"):
            return {"job_id": job_id, "curate_status": job["curate_status"]}
        self.repo.update_job(job_id, auto_curate=req.model_dump(), curate_status="pending")
        # Re-read: the last slice may have finished since the first lookup.
        if self._job(job_id)["status"] == JobStatus.READY.value:
            self.worker.enqueue_curate(job_id)
            note = "Curation queued."
        else:
            note = "Curation will start automatically when all slices are transcribed."
        return {"job_id": job_id, "curate_status": "pending", "note": note}

    # --- cleanup --------------------------------------------------------------------------
    def delete_job(self, job_id: str) -> dict[str, Any]:
        if self.repo.get_job(job_id) is None:
            raise ServiceError(f"Job {job_id} not found.", 404)
        freed = self.storage.delete_job(job_id)
        self.repo.delete_job(job_id)
        return {"job_id": job_id, "deleted": True, "freed_mb": round(freed / 1e6, 1)}


def _save(src: BinaryIO, dst: Path, max_bytes: int) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    size = 0
    try:
        with open(tmp, "wb") as f:
            while chunk := src.read(4 * 1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise ServiceError(
                        f"Upload is over the {max_bytes / 2**20:g} MB limit (VODCUT_MAX_UPLOAD_MB).",
                        413,
                    )
                f.write(chunk)
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)
