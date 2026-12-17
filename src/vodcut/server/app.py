"""FastAPI HTTP API + background worker + Streamable HTTP MCP at ``/mcp``."""

from __future__ import annotations

import hmac
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Body, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from vodcut import __version__
from vodcut.config import Settings, get_settings
from vodcut.media import ffmpeg as ff
from vodcut.models import AutoCurateRequest, ClipSpec, JobCreate, RenderRequest
from vodcut.server.db import Repository
from vodcut.server.mcp_server import LocalBackend, build_mcp
from vodcut.server.service import ServiceError, VodcutService
from vodcut.server.storage import Storage, slugify
from vodcut.server.worker import Worker

log = logging.getLogger("vodcut.server")
JOB_ID = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]


class BatchBody(BaseModel):
    clips: list[ClipSpec] = Field(min_length=1, max_length=15)


class BearerAuthMiddleware:
    """Pure-ASGI bearer check for /api and /mcp (keeps streaming responses unbuffered)."""

    def __init__(self, app, api_key: str) -> None:
        self.app = app
        self.expected = f"Bearer {api_key}".encode() if api_key else b""

    async def __call__(self, scope, receive, send):
        if self.expected and scope["type"] == "http":
            path: str = scope.get("path", "")
            if path.startswith(("/api", "/mcp")):
                got = dict(scope.get("headers") or []).get(b"authorization", b"")
                if not hmac.compare_digest(got, self.expected):
                    body = json.dumps({"detail": "Missing or invalid bearer token."}).encode()
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 401,
                            "headers": [
                                (b"content-type", b"application/json"),
                                (b"www-authenticate", b"Bearer"),
                            ],
                        }
                    )
                    await send({"type": "http.response.body", "body": body})
                    return
        await self.app(scope, receive, send)


class UploadLimitMiddleware:
    """Reject oversized requests by Content-Length, before the body is spooled to disk."""

    def __init__(self, app, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes + 1024 * 1024  # room for the multipart framing

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            length = dict(scope.get("headers") or []).get(b"content-length", b"")
            if length.isdigit() and int(length) > self.max_bytes:
                resp = JSONResponse(
                    {"detail": "Upload is too large (VODCUT_MAX_UPLOAD_MB)."}, status_code=413
                )
                await resp(scope, receive, send)
                return
        await self.app(scope, receive, send)


def create_app(
    settings: Settings | None = None,
    transcriber: Any = None,
    curator_factory: Any = None,
) -> FastAPI:
    settings = settings or get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    repo = Repository(settings.db_path)
    storage = Storage(settings.jobs_dir)
    worker = Worker(
        settings, repo, storage, transcriber=transcriber, curator_factory=curator_factory
    )
    service = VodcutService(settings, repo, storage, worker)

    from mcp.server.transport_security import TransportSecuritySettings

    mcp = build_mcp(LocalBackend(service))
    mcp_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        # LAN/Tailscale hosts are expected; access control is the bearer key.
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ff.check_binaries()
        if not ff.has_filter("rubberband"):
            log.warning(
                "ffmpeg lacks the rubberband filter; voice FX will use asetrate/atempo fallback"
            )
        if not settings.api_key:
            log.warning(
                "VODCUT_API_KEY is not set: /api and /mcp are open to anyone on the network"
            )
        await worker.start()
        await worker.recover()
        async with mcp.session_manager.run():
            yield
        await worker.stop()
        repo.close()

    app = FastAPI(title="vodcut", version=__version__, lifespan=lifespan)
    app.state.service = service
    app.state.worker = worker
    app.state.settings = settings
    app.add_middleware(UploadLimitMiddleware, max_bytes=settings.max_upload_bytes)
    app.add_middleware(BearerAuthMiddleware, api_key=settings.api_key)

    @app.exception_handler(ServiceError)
    async def _service_error(_req: Request, exc: ServiceError):
        return JSONResponse({"detail": exc.message}, status_code=exc.status_code)

    @app.exception_handler(ValueError)
    async def _value_error(_req: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    # --- health -------------------------------------------------------------------------
    @app.get("/health")
    async def health() -> dict[str, Any]:
        try:
            rubberband = ff.has_filter("rubberband")
            ffmpeg_ok = True
        except Exception:
            rubberband = ffmpeg_ok = False
        return {
            "status": "ok",
            "version": __version__,
            "ffmpeg": ffmpeg_ok,
            "rubberband": rubberband,
        }

    # --- jobs ---------------------------------------------------------------------------
    @app.post("/api/jobs", status_code=201)
    async def create_job(req: JobCreate) -> dict[str, Any]:
        return service.create_job(req)

    @app.get("/api/jobs")
    async def list_jobs(limit: int = Query(10, ge=1, le=100)) -> dict[str, Any]:
        return service.list_jobs(limit)

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: JOB_ID) -> dict[str, Any]:
        return service.job_state(job_id)

    @app.get("/api/jobs/{job_id}/status")
    async def job_status(job_id: JOB_ID) -> dict[str, Any]:
        return service.job_status(job_id)

    @app.delete("/api/jobs/{job_id}")
    async def delete_job(job_id: JOB_ID) -> dict[str, Any]:
        return service.delete_job(job_id)

    @app.post("/api/jobs/{job_id}/proxy")
    async def upload_proxy(
        job_id: JOB_ID,
        proxy: UploadFile = File(...),
        chat: UploadFile | None = File(None),
        top_k: int | None = Form(None),
    ) -> dict[str, Any]:
        suffix = Path(proxy.filename or "proxy.mkv").suffix.lower()
        return await service.ingest_proxy(
            job_id, proxy.file, suffix, chat.file if chat is not None else None, top_k
        )

    # --- candidates ---------------------------------------------------------------------
    @app.get("/api/jobs/{job_id}/candidates")
    async def list_candidates(
        job_id: JOB_ID,
        min_score: float = Query(0.0, ge=0, le=1),
        limit: int = Query(25, ge=1, le=50),
    ) -> dict[str, Any]:
        return service.list_candidates(job_id, min_score, limit)

    @app.get("/api/jobs/{job_id}/candidates/{candidate_id}/words")
    async def candidate_words(
        job_id: JOB_ID, candidate_id: JOB_ID, include_words: bool = False
    ) -> dict[str, Any]:
        return service.candidate_words(job_id, candidate_id, include_words)

    @app.post("/api/jobs/{job_id}/candidates/{candidate_id}/slice")
    async def upload_slice(
        job_id: JOB_ID,
        candidate_id: JOB_ID,
        file: UploadFile = File(...),
        actual_start_sec: float | None = Form(None),
    ) -> dict[str, Any]:
        return await service.ingest_slice(job_id, candidate_id, file.file, actual_start_sec)

    @app.post("/api/jobs/{job_id}/candidates/{candidate_id}/skip")
    async def skip_candidate(job_id: JOB_ID, candidate_id: JOB_ID) -> dict[str, Any]:
        return await service.skip_candidate(job_id, candidate_id)

    # --- curation & renders ---------------------------------------------------------------
    @app.post("/api/jobs/{job_id}/auto-curate", status_code=202)
    async def auto_curate(
        job_id: JOB_ID, req: AutoCurateRequest = Body(default_factory=AutoCurateRequest)
    ) -> dict[str, Any]:
        return await service.request_auto_curate(job_id, req)

    @app.post("/api/jobs/{job_id}/renders", status_code=202)
    async def queue_render(job_id: JOB_ID, req: RenderRequest) -> dict[str, Any]:
        return service.queue_render(job_id, req)

    @app.post("/api/jobs/{job_id}/renders/batch", status_code=202)
    async def queue_batch(job_id: JOB_ID, body: BatchBody) -> dict[str, Any]:
        return service.queue_batch(job_id, body.clips)

    @app.get("/api/jobs/{job_id}/renders")
    async def list_renders(job_id: JOB_ID) -> dict[str, Any]:
        return service.list_renders(job_id)

    @app.get("/api/jobs/{job_id}/renders/{render_id}/download")
    async def download(job_id: JOB_ID, render_id: JOB_ID) -> FileResponse:
        path, title = service.render_file(job_id, render_id)
        return FileResponse(
            path, media_type="video/mp4", filename=f"{render_id}_{slugify(title)}.mp4"
        )

    # MCP must be mounted last: it is a catch-all ASGI app serving only /mcp.
    app.mount("/", mcp_app)
    return app


def serve(host: str | None = None, port: int | None = None, log_level: str = "info") -> None:
    import uvicorn

    s = get_settings()
    logging.basicConfig(
        level=log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # Stateless MCP logs a line per request at INFO; keep the server log readable.
    logging.getLogger("mcp.server.streamable_http").setLevel(logging.WARNING)
    logging.getLogger("mcp.server.streamable_http_manager").setLevel(logging.WARNING)
    uvicorn.run(create_app(s), host=host or s.host, port=port or s.port, log_level=log_level)
