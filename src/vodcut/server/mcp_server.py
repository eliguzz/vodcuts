"""vodcut MCP server: exactly six small tools tuned for Qwen4-35B-A3B (via Hermes Agent).

* Mounted on the FastAPI app at ``/mcp`` (Streamable HTTP, stateless, JSON responses) and
  backed directly by the in-process :class:`~vodcut.server.service.VodcutService`.
* ``vodcut-mcp`` runs the same six tools over **stdio**, backed by the server's REST API, so
  an agent on any machine can spawn it without touching the server's database or worker.

Tool responses are compact JSON objects. Errors are returned as ``{"error": "..."}`` with a
self-correcting hint — never a traceback.
"""

from __future__ import annotations

import argparse
import logging
from typing import Annotated, Any, Literal, Protocol

import httpx
from pydantic import Field

from vodcut.models import DEFAULT_PILL_COLOR, ClipSpec, RenderRequest

log = logging.getLogger("vodcut.mcp")

INSTRUCTIONS = (
    "vodcut turns long gaming VODs into captioned vertical clips. Workflow: list_jobs → "
    "get_job_status (wait until candidates are transcribed) → list_candidates → "
    "get_candidate_words for promising ones → render_batch with 10-12 picks. All start_sec/"
    "end_sec values are SLICE-RELATIVE seconds exactly as shown by get_candidate_words. "
    "peak_sec is usually the reaction: start clips 8-20 s earlier so viewers see the "
    "lead-up. Renders run in the background; poll get_job_status."
)

TOOL_NAMES = (
    "list_jobs",
    "get_job_status",
    "list_candidates",
    "get_candidate_words",
    "render_clip",
    "render_batch",
)


class Backend(Protocol):
    async def list_jobs(self, limit: int) -> dict[str, Any]: ...
    async def job_status(self, job_id: str) -> dict[str, Any]: ...
    async def list_candidates(
        self, job_id: str, min_score: float, limit: int
    ) -> dict[str, Any]: ...
    async def candidate_words(self, job_id: str, candidate_id: str) -> dict[str, Any]: ...
    async def render_clip(self, job_id: str, spec: ClipSpec) -> dict[str, Any]: ...
    async def render_batch(self, job_id: str, clips: list[ClipSpec]) -> dict[str, Any]: ...


class LocalBackend:
    """In-process backend (used when mounted inside the FastAPI server)."""

    def __init__(self, service: Any) -> None:
        self.svc = service

    async def _call(self, fn, *args) -> dict[str, Any]:
        from vodcut.server.service import ServiceError

        try:
            return fn(*args)
        except ServiceError as exc:
            return {"error": exc.message}

    async def list_jobs(self, limit: int) -> dict[str, Any]:
        return await self._call(self.svc.list_jobs, limit)

    async def job_status(self, job_id: str) -> dict[str, Any]:
        return await self._call(self.svc.job_status, job_id)

    async def list_candidates(self, job_id: str, min_score: float, limit: int) -> dict[str, Any]:
        return await self._call(self.svc.list_candidates, job_id, min_score, limit)

    async def candidate_words(self, job_id: str, candidate_id: str) -> dict[str, Any]:
        return await self._call(self.svc.candidate_words, job_id, candidate_id)

    async def render_clip(self, job_id: str, spec: ClipSpec) -> dict[str, Any]:
        return await self._call(
            self.svc.queue_render, job_id, RenderRequest(**spec.model_dump()), "mcp"
        )

    async def render_batch(self, job_id: str, clips: list[ClipSpec]) -> dict[str, Any]:
        return await self._call(self.svc.queue_batch, job_id, clips, "mcp")


class HttpBackend:
    """REST-backed implementation for the stdio entrypoint."""

    def __init__(self, server_url: str, api_key: str = "", timeout: float = 30.0) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = httpx.AsyncClient(
            base_url=server_url.rstrip("/"), headers=headers, timeout=timeout
        )

    async def _req(self, method: str, url: str, **kw: Any) -> dict[str, Any]:
        try:
            resp = await self.http.request(method, url, **kw)
        except httpx.HTTPError as exc:
            return {"error": f"vodcut server unreachable at {self.http.base_url}: {exc}"}
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail")
            except ValueError:
                detail = resp.text[:300]
            return {"error": detail if isinstance(detail, str) else str(detail)}
        return resp.json()

    async def list_jobs(self, limit: int) -> dict[str, Any]:
        return await self._req("GET", "/api/jobs", params={"limit": limit})

    async def job_status(self, job_id: str) -> dict[str, Any]:
        return await self._req("GET", f"/api/jobs/{job_id}/status")

    async def list_candidates(self, job_id: str, min_score: float, limit: int) -> dict[str, Any]:
        return await self._req(
            "GET", f"/api/jobs/{job_id}/candidates", params={"min_score": min_score, "limit": limit}
        )

    async def candidate_words(self, job_id: str, candidate_id: str) -> dict[str, Any]:
        return await self._req("GET", f"/api/jobs/{job_id}/candidates/{candidate_id}/words")

    async def render_clip(self, job_id: str, spec: ClipSpec) -> dict[str, Any]:
        return await self._req("POST", f"/api/jobs/{job_id}/renders", json=spec.model_dump())

    async def render_batch(self, job_id: str, clips: list[ClipSpec]) -> dict[str, Any]:
        body = {"clips": [c.model_dump() for c in clips]}
        return await self._req("POST", f"/api/jobs/{job_id}/renders/batch", json=body)


def build_mcp(backend: Backend):
    """Create the MCP server (mcp>=2 ``MCPServer``, the successor of ``FastMCP``)."""
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("The MCP SDK is missing: pip install 'vodcut[mcp]'") from exc

    mcp = MCPServer(name="vodcut", instructions=INSTRUCTIONS)

    @mcp.tool()
    async def list_jobs(limit: Annotated[int, Field(ge=1, le=50)] = 10) -> dict[str, Any]:
        """List recent VOD jobs (job_id, source_name, status, candidate_count, rendered_count)."""
        return await backend.list_jobs(limit)

    @mcp.tool()
    async def get_job_status(job_id: str) -> dict[str, Any]:
        """Job stage, transcription progress, render statuses and a next_step hint."""
        return await backend.job_status(job_id)

    @mcp.tool()
    async def list_candidates(
        job_id: str,
        min_score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0,
        limit: Annotated[int, Field(ge=1, le=50)] = 25,
    ) -> dict[str, Any]:
        """Candidate moments: id, rank, score, reason, VOD timestamp, slice length, transcript."""
        return await backend.list_candidates(job_id, min_score, limit)

    @mcp.tool()
    async def get_candidate_words(job_id: str, candidate_id: str) -> dict[str, Any]:
        """Numbered transcript phrases [start-end] (slice-relative s), peak_sec (the reaction)
        and suggested_range. Start 8-20 s before peak_sec so the lead-up is included."""
        return await backend.candidate_words(job_id, candidate_id)

    @mcp.tool()
    async def render_clip(
        job_id: str,
        candidate_id: str,
        start_sec: Annotated[
            float | None, Field(description="Slice-relative start (s); omit=auto")
        ] = None,
        end_sec: Annotated[
            float | None, Field(description="Slice-relative end (s); omit=auto")
        ] = None,
        title: Annotated[str, Field(max_length=80)] = "",
        pill_color: Literal["red", "blue", "green", "amber", "purple"] = DEFAULT_PILL_COLOR,
        voice_fx: Annotated[
            bool, Field(description="Pitch-down sentence endings (comedic)")
        ] = False,
    ) -> dict[str, Any]:
        """Queue one captioned clip render. Returns immediately with render_id and status."""
        spec = ClipSpec(
            candidate_id=candidate_id,
            start_sec=start_sec,
            end_sec=end_sec,
            title=title,
            pill_color=pill_color,
            voice_fx=voice_fx,
        )
        return await backend.render_clip(job_id, spec)

    @mcp.tool()
    async def render_batch(
        job_id: str,
        clips: Annotated[list[ClipSpec], Field(min_length=1, max_length=15)],
    ) -> dict[str, Any]:
        """Queue up to 15 clip renders in one call (ideal for your top 10-12 picks)."""
        return await backend.render_batch(job_id, clips)

    return mcp


def main(argv: list[str] | None = None) -> None:
    """``vodcut-mcp``: stdio MCP server that proxies to a running vodcut server's REST API."""
    import asyncio

    from vodcut.config import get_settings

    s = get_settings()
    p = argparse.ArgumentParser(prog="vodcut-mcp", description=main.__doc__)
    p.add_argument("--server", default=s.server_url, help="vodcut server URL (VODCUT_SERVER_URL)")
    p.add_argument("--api-key", default=s.api_key, help="Bearer key (VODCUT_API_KEY)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)  # stdout is the protocol channel; logs → stderr
    mcp = build_mcp(HttpBackend(a.server, a.api_key))
    asyncio.run(mcp.run_stdio_async())


if __name__ == "__main__":  # pragma: no cover
    main()
