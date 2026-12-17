"""vodcut CLI (Fedora gaming PC side + ``serve`` for the Ubuntu server).

Client commands only need ffmpeg/ffprobe + httpx; server-only dependencies are imported lazily.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.table import Table

from vodcut import __version__
from vodcut.media import ffmpeg as ff

app = typer.Typer(
    name="vodcut",
    help="Turn long vertical gaming VODs into captioned short clips (proxy → slice → render).",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

ServerOpt = Annotated[
    str, typer.Option("--server", "-s", envvar="VODCUT_SERVER_URL", help="vodcut server URL")
]
ApiKeyOpt = Annotated[
    str,
    typer.Option("--api-key", envvar="VODCUT_API_KEY", help="Bearer key (if the server sets one)"),
]
DEFAULT_SERVER = "http://localhost:8000"
UPLOAD_CONCURRENCY = 4
TERMINAL_RENDER = {"done", "failed"}


def _client(server: str, api_key: str, timeout: float = 60.0) -> httpx.Client:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    return httpx.Client(
        base_url=server.rstrip("/"), headers=headers, timeout=httpx.Timeout(timeout, connect=10)
    )


def _check(resp: httpx.Response) -> Any:
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail")
        except ValueError:
            detail = resp.text[:500]
        console.print(f"[bold red]Server error {resp.status_code}:[/] {detail}")
        raise typer.Exit(1)
    return resp.json()


def _fmt_ts(sec: float | None) -> str:
    if sec is None:
        return "-"
    s = int(sec)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


class _ProgressFile:
    """File wrapper that advances a rich progress task as httpx reads it."""

    def __init__(self, path: Path, progress: Progress, task: Any) -> None:
        self._f = open(path, "rb")  # noqa: SIM115 - closed by close()
        self._p, self._t = progress, task
        self.name = path.name

    def read(self, n: int = -1) -> bytes:
        data = self._f.read(n)
        self._p.advance(self._t, len(data))
        return data

    # httpx uses these to compute Content-Length (otherwise it falls back to chunked).
    def fileno(self) -> int:
        return self._f.fileno()

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._f.seek(offset, whence)

    def tell(self) -> int:
        return self._f.tell()

    def close(self) -> None:
        self._f.close()


def _progress(transfer: bool = False) -> Progress:
    cols = [TextColumn("[bold]{task.description}"), BarColumn(), TaskProgressColumn()]
    if transfer:
        cols += [DownloadColumn(), TransferSpeedColumn()]
    cols.append(TimeRemainingColumn())
    return Progress(*cols, console=console)


# ------------------------------------------------------------------------------------------
# submit
# ------------------------------------------------------------------------------------------
@app.command()
def submit(
    video_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Raw VOD file")],
    server: ServerOpt = DEFAULT_SERVER,
    api_key: ApiKeyOpt = "",
    chat: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="TwitchDownloader chat JSON")
    ] = None,
    top: Annotated[int, typer.Option("--top", min=1, max=50, help="Candidates to detect")] = 25,
    auto: Annotated[
        bool, typer.Option("--auto", help="Let the server's LLM pick & render clips")
    ] = False,
    clips: Annotated[int, typer.Option(min=1, max=15, help="Clips to pick with --auto")] = 10,
    pill_color: Annotated[str, typer.Option(help="purple|red|blue|green|amber")] = "purple",
    voice_fx: Annotated[
        bool, typer.Option("--voice-fx", help="Allow voice FX in --auto picks")
    ] = False,
    vocab: Annotated[
        str, typer.Option(help="Game jargon / names to prime Whisper (initial_prompt)")
    ] = "",
    wait: Annotated[
        bool, typer.Option("--wait", help="Wait for the server; with --auto, download the clips")
    ] = False,
    out: Annotated[Path, typer.Option(help="Download dir for --wait")] = Path("./clips"),
    keep_temp: Annotated[bool, typer.Option(help="Keep the proxy/slices scratch dir")] = False,
) -> None:
    """Proxy → upload → detect → lossless slice → upload slices (never uploads the raw VOD)."""
    ff.check_binaries()
    info = ff.probe(video_path)
    if not info.has_video or info.duration <= 0:
        console.print("[red]Not a readable video file.[/]")
        raise typer.Exit(1)
    console.print(
        f"[bold]{video_path.name}[/]  {info.width}x{info.height} @ {info.fps:g} fps, "
        f"{_fmt_ts(info.duration)}  (encoder for proxy: {ff.pick_video_encoder()})"
    )
    with _client(server, api_key, timeout=900) as http:
        try:
            _check(http.get("/health"))
        except httpx.HTTPError as exc:
            console.print(f"[red]Cannot reach vodcut server at {server}: {exc}[/]")
            raise typer.Exit(1) from exc

        job = _check(
            http.post(
                "/api/jobs",
                json={
                    "source_name": video_path.name,
                    "duration_sec": info.duration,
                    "width": info.width,
                    "height": info.height,
                    "fps": info.fps or 30.0,
                    "whisper_prompt": vocab,
                },
            )
        )
        job_id = job["job_id"]
        console.print(f"Job [bold cyan]{job_id}[/] created")
        scratch = Path(tempfile.mkdtemp(prefix=f"vodcut-{job_id}-"))
        try:
            # Phase 1: proxy
            proxy = scratch / "proxy.mkv"
            with _progress() as prog:
                task = prog.add_task("Building proxy", total=info.duration)
                ff.build_proxy(
                    video_path,
                    proxy,
                    on_progress=lambda s: prog.update(task, completed=s),
                    duration=info.duration,
                )
            size_mb = proxy.stat().st_size / 1e6
            console.print(f"Proxy: {size_mb:.1f} MB")
            with _progress(transfer=True) as prog:
                task = prog.add_task("Uploading proxy", total=proxy.stat().st_size)
                pf = _ProgressFile(proxy, prog, task)
                files: dict[str, Any] = {"proxy": ("proxy.mkv", pf, "video/x-matroska")}
                cf = chat.open("rb") if chat else None
                if cf:
                    files["chat"] = ("chat.json", cf, "application/json")
                try:
                    res = _check(
                        http.post(
                            f"/api/jobs/{job_id}/proxy", files=files, data={"top_k": str(top)}
                        )
                    )
                finally:
                    pf.close()
                    if cf:
                        cf.close()
            cands = res["candidates"]
            console.print(f"Detected [bold]{len(cands)}[/] candidate moments")
            if not cands:
                return

            # Phase 2: lossless slices
            sliced: list[tuple[dict, Path, float]] = []
            with _progress() as prog:
                task = prog.add_task("Slicing (stream copy)", total=len(cands))
                for c in cands:
                    dst = scratch / f"{c['candidate_id']}.mp4"
                    try:
                        si = ff.lossless_slice(
                            video_path, c["slice_start_sec"], c["slice_end_sec"], dst
                        )
                        sliced.append((c, dst, si.actual_start))
                    except ff.FFmpegError as exc:
                        console.print(
                            f"[yellow]slice {c['candidate_id']} failed, skipping: {exc}[/]"
                        )
                        http.post(f"/api/jobs/{job_id}/candidates/{c['candidate_id']}/skip")
                    prog.advance(task)
            total_bytes = sum(p.stat().st_size for _, p, _ in sliced)
            console.print(f"{len(sliced)} slices, {total_bytes / 1e6:.0f} MB total")
            asyncio.run(_upload_slices(server, api_key, job_id, sliced, total_bytes))

            if auto:
                r = _check(
                    http.post(
                        f"/api/jobs/{job_id}/auto-curate",
                        json={"clips": clips, "pill_color": pill_color, "allow_voice_fx": voice_fx},
                    )
                )
                console.print(f"Auto-curate: {r.get('note', r['curate_status'])}")
        finally:
            if keep_temp:
                console.print(f"Scratch kept at {scratch}")
            else:
                shutil.rmtree(scratch, ignore_errors=True)

        console.print(f"\n[bold green]Uploaded.[/] Job id: [bold cyan]{job_id}[/]")
        if not wait:
            console.print(
                f"Your PC is free. Check progress with `vodcut status {job_id}`, fetch clips with "
                f"`vodcut pull {job_id} --out {out}`."
            )
            return
        _wait_for(http, job_id, expect_renders=auto)
        if auto:
            _pull(http, job_id, out, cleanup=False)
        else:
            console.print(
                f"Transcripts are ready. Pick clips with `vodcut curate {job_id}` or your agent."
            )


async def _upload_slices(
    server: str, api_key: str, job_id: str, sliced: list[tuple[dict, Path, float]], total: int
) -> None:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    sem = asyncio.Semaphore(UPLOAD_CONCURRENCY)
    failures: list[str] = []
    async with httpx.AsyncClient(
        base_url=server.rstrip("/"), headers=headers, timeout=httpx.Timeout(600, connect=10)
    ) as http:
        with _progress(transfer=True) as prog:
            task = prog.add_task(f"Uploading slices x{UPLOAD_CONCURRENCY}", total=total)

            async def one(c: dict, path: Path, actual_start: float) -> None:
                async with sem:
                    pf = _ProgressFile(path, prog, task)
                    try:
                        r = await http.post(
                            f"/api/jobs/{job_id}/candidates/{c['candidate_id']}/slice",
                            files={"file": (path.name, pf, "video/mp4")},
                            data={"actual_start_sec": f"{actual_start:.3f}"},
                        )
                        if r.status_code >= 400:
                            failures.append(f"{c['candidate_id']}: {r.text[:200]}")
                    except httpx.HTTPError as exc:
                        failures.append(f"{c['candidate_id']}: {exc}")
                    finally:
                        pf.close()

            await asyncio.gather(*(one(*s) for s in sliced))
        for cid in (f.split(":")[0] for f in failures):
            await http.post(f"/api/jobs/{job_id}/candidates/{cid}/skip")
    for f in failures:
        console.print(f"[yellow]upload failed (skipped) {f}[/]")


def _wait_for(http: httpx.Client, job_id: str, expect_renders: bool, poll: float = 5.0) -> dict:
    with console.status("Waiting for the server...") as st:
        while True:
            job = _check(http.get(f"/api/jobs/{job_id}"))
            cands = job["candidates"]
            done = sum(c["status"] in ("transcribed", "skipped", "failed") for c in cands)
            renders = job["renders"]
            rdone = sum(r["status"] in TERMINAL_RENDER for r in renders)
            st.update(
                f"[bold]{job['status']}[/] · transcribed {done}/{len(cands)} · "
                f"curate {job['curate_status']} · renders {rdone}/{len(renders)}"
            )
            if job["status"] == "failed":
                console.print(f"[red]Job failed: {job['error']}[/]")
                raise typer.Exit(1)
            if job["status"] == "ready":
                if not expect_renders:
                    return job
                if job["curate_status"] == "failed":
                    console.print(f"[red]Auto-curate failed: {job.get('curate_info')}[/]")
                    raise typer.Exit(1)
                if job["curate_status"] == "done" and rdone == len(renders):
                    return job
            time.sleep(poll)


# ------------------------------------------------------------------------------------------
# status / jobs
# ------------------------------------------------------------------------------------------
@app.command()
def status(job_id: str, server: ServerOpt = DEFAULT_SERVER, api_key: ApiKeyOpt = "") -> None:
    """Show candidates and renders for a job."""
    with _client(server, api_key) as http:
        job = _check(http.get(f"/api/jobs/{job_id}"))
    console.print(
        f"[bold cyan]{job['job_id']}[/] {job['source_name']} · [bold]{job['status']}[/] · "
        f"curate: {job['curate_status']}"
    )
    t = Table("id", "score", "VOD", "len", "status", "reason", "transcript", title="Candidates")
    for c in job["candidates"]:
        dur = c["slice_duration_sec"] or (c["slice_end_sec"] - c["slice_start_sec"])
        t.add_row(
            c["candidate_id"], f"{c['score']:.2f}", _fmt_ts(c["vod_start_sec"]), f"{dur:.0f}s",
            c["status"], c["reason"][:40], (c["transcript_text"] or "")[:50],
        )  # fmt: skip
    console.print(t)
    if job["renders"]:
        r = Table("render", "cand", "range", "fx", "status", "title", title="Renders")
        for x in job["renders"]:
            r.add_row(
                x["render_id"], x["candidate_id"],
                f"{x['clip_start_sec']:.1f}-{x['clip_end_sec']:.1f}", "y" if x["voice_fx"] else "",
                x["status"] + (f" ({x['error'][:40]})" if x.get("error") else ""), x["title"],
            )  # fmt: skip
        console.print(r)


@app.command()
def jobs(server: ServerOpt = DEFAULT_SERVER, api_key: ApiKeyOpt = "", limit: int = 10) -> None:
    """List recent jobs."""
    with _client(server, api_key) as http:
        data = _check(http.get("/api/jobs", params={"limit": limit}))
    t = Table("job", "source", "status", "candidates", "rendered", "created")
    for j in data["jobs"]:
        t.add_row(
            j["job_id"], j["source_name"], j["status"], str(j["candidate_count"]),
            str(j["rendered_count"]), time.strftime("%Y-%m-%d %H:%M", time.localtime(j["created_at"])),
        )  # fmt: skip
    console.print(t)


# ------------------------------------------------------------------------------------------
# pull
# ------------------------------------------------------------------------------------------
def _slug(text: str) -> str:
    import re

    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:48].rstrip("_") or "clip"


def _pull(http: httpx.Client, job_id: str, out: Path, cleanup: bool) -> int:
    job = _check(http.get(f"/api/jobs/{job_id}"))
    done = [r for r in job["renders"] if r["status"] == "done"]
    if not done:
        console.print("No finished renders yet.")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for i, r in enumerate(done, 1):
        name = f"{i:02d}_{_slug(r['title'] or r['candidate_id'])}.mp4"
        dst = out / name
        part = dst.with_suffix(".mp4.part")
        with http.stream("GET", f"/api/jobs/{job_id}/renders/{r['render_id']}/download") as resp:
            if resp.status_code >= 400:
                console.print(f"[yellow]skip {r['render_id']}: HTTP {resp.status_code}[/]")
                continue
            with part.open("wb") as f:
                for chunk in resp.iter_bytes(1 << 20):
                    f.write(chunk)
        part.replace(dst)
        n += 1
        console.print(f"  ✓ {dst}")
    console.print(f"[green]Downloaded {n} clip(s) to {out}[/]")
    if cleanup and n == len(done):
        _check(http.delete(f"/api/jobs/{job_id}"))
        console.print("Server files cleaned up.")
    return n


@app.command()
def pull(
    job_id: str,
    out: Annotated[Path, typer.Option(help="Output directory")] = Path("./clips"),
    cleanup: Annotated[
        bool, typer.Option("--cleanup", help="Delete server files afterwards")
    ] = False,
    server: ServerOpt = DEFAULT_SERVER,
    api_key: ApiKeyOpt = "",
) -> None:
    """Download all finished clips (01_title_slug.mp4, ...)."""
    with _client(server, api_key, timeout=600) as http:
        _pull(http, job_id, out, cleanup)


# ------------------------------------------------------------------------------------------
# render / curate
# ------------------------------------------------------------------------------------------
@app.command()
def render(
    job_id: str,
    candidate_id: str,
    start: Annotated[float | None, typer.Option(help="Slice-relative start (s)")] = None,
    end: Annotated[float | None, typer.Option(help="Slice-relative end (s)")] = None,
    title: str = "",
    pill_color: str = "purple",
    voice_fx: Annotated[bool, typer.Option("--voice-fx")] = False,
    fx_mode: Annotated[str | None, typer.Option(help="end|start|both")] = None,
    fx_pitch: Annotated[float | None, typer.Option(help="Semitones, e.g. -3")] = None,
    fx_speed: Annotated[float | None, typer.Option(help="Edge speed factor, e.g. 1.2")] = None,
    server: ServerOpt = DEFAULT_SERVER,
    api_key: ApiKeyOpt = "",
) -> None:
    """Queue one clip render manually."""
    body = {
        "candidate_id": candidate_id, "start_sec": start, "end_sec": end, "title": title,
        "pill_color": pill_color, "voice_fx": voice_fx, "voice_fx_edge_mode": fx_mode,
        "voice_fx_pitch_semitones": fx_pitch, "voice_fx_speed": fx_speed,
    }  # fmt: skip
    with _client(server, api_key) as http:
        r = _check(http.post(f"/api/jobs/{job_id}/renders", json=body))
    console.print_json(json.dumps(r))


@app.command()
def curate(
    job_id: str,
    clips: Annotated[int, typer.Option(min=1, max=15)] = 10,
    pill_color: str = "purple",
    voice_fx: Annotated[bool, typer.Option("--voice-fx")] = False,
    server: ServerOpt = DEFAULT_SERVER,
    api_key: ApiKeyOpt = "",
) -> None:
    """Ask the server's LLM to pick and render clips for an existing job."""
    with _client(server, api_key) as http:
        r = _check(
            http.post(
                f"/api/jobs/{job_id}/auto-curate",
                json={"clips": clips, "pill_color": pill_color, "allow_voice_fx": voice_fx},
            )
        )
    console.print_json(json.dumps(r))


# ------------------------------------------------------------------------------------------
# server / eval
# ------------------------------------------------------------------------------------------
@app.command()
def serve(
    host: Annotated[str | None, typer.Option(help="Bind host (VODCUT_HOST)")] = None,
    port: Annotated[int | None, typer.Option(help="Bind port (VODCUT_PORT)")] = None,
    log_level: str = "info",
) -> None:
    """Run the server: FastAPI + background worker + MCP at /mcp."""
    try:
        from vodcut.server.app import serve as _serve
    except ImportError as exc:
        console.print("[red]Server extras missing: pip install 'vodcut\\[server,whisper]'[/]")
        raise typer.Exit(1) from exc
    _serve(host, port, log_level)


@app.command("eval")
def eval_cmd(
    dataset: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Eval dataset JSON")],
    k: Annotated[int, typer.Option(help="Top-K predictions to score")] = 10,
    llm: Annotated[
        bool, typer.Option("--llm", help="Also run the LLM reranker (Stage 1+2)")
    ] = False,
    report: Annotated[Path | None, typer.Option(help="Write a JSON report here")] = None,
) -> None:
    """Score Stage 1 (DSP) and optionally Stage 1+2 (DSP + LLM) against ground-truth clips."""
    from vodcut.evals.runner import print_report, run_eval

    result = run_eval(dataset, k=k, use_llm=llm)
    print_report(result, console)
    if report:
        report.write_text(json.dumps(result, indent=2))
        console.print(f"Report written to {report}")


@app.command("eval-export")
def eval_export(
    job_id: str,
    out: Annotated[Path, typer.Option(help="Candidates JSON to write")],
    server: ServerOpt = DEFAULT_SERVER,
    api_key: ApiKeyOpt = "",
) -> None:
    """Export a finished job's candidates + word timestamps as an eval candidates file."""
    with _client(server, api_key) as http:
        job = _check(http.get(f"/api/jobs/{job_id}"))
        items = []
        for c in job["candidates"]:
            if c["status"] != "transcribed":
                continue
            w = _check(
                http.get(
                    f"/api/jobs/{job_id}/candidates/{c['candidate_id']}/words",
                    params={"include_words": "true"},
                )
            )
            items.append(
                {
                    "candidate_id": c["candidate_id"], "rank": c["rank"], "score": c["score"],
                    "reason": c["reason"], "vod_start_sec": c["vod_start_sec"],
                    "vod_end_sec": c["vod_end_sec"], "vod_peak_sec": c.get("vod_peak_sec"),
                    "slice_start_sec": c["slice_start_sec"],
                    "slice_duration_sec": c["slice_duration_sec"], "words": w["words"],
                }
            )  # fmt: skip
    out.write_text(
        json.dumps(
            {"job_id": job_id, "source_name": job["source_name"], "candidates": items}, indent=1
        )
    )
    console.print(f"Wrote {len(items)} candidates to {out}")


@app.command()
def version() -> None:
    """Print the vodcut version."""
    console.print(__version__)


if __name__ == "__main__":  # pragma: no cover
    app()
