# vodcut

Headless VOD highlight detection, **Pepper-style animated captions** and a **6-tool MCP server**:
it turns multi-hour vertical (9:16) gaming VODs into 10–12 captioned short clips, and the raw
20 GB recording never leaves your gaming PC.

* **Two-phase proxy-then-slice protocol:** the client uploads a ~10 MB/hour analysis proxy. The
  server finds candidate moments, and the client stream-copies (`-c copy`) and uploads only
  those ranges.
* **Six-signal DSP detector** (loudness, spectral-flux transients, motion, cuts, flash, chat
  bursts) built on streaming NumPy over ffmpeg pipes.
* **faster-whisper** word timestamps (CPU int8 by default, so it never competes with your LLM
  for VRAM).
* **Pure-Python caption renderer** (Pillow RGBA strips + frame cache + ffmpeg overlay pipe)
  that reproduces the tscaps "Pepper" look: Anton uppercase, a thick outline, a drop shadow, and
  a rounded pill behind the active word with a 0.16 s scale-pop. No browser is involved.
* **Optional sentence-edge voice FX** (pitch-down, optional micro speed-up). A/V and captions
  stay locked within 50 ms (measured: ≤ 1 video frame).
* **FastAPI + async worker + SQLite (WAL)** with crash recovery, TTL garbage collection,
  optional bearer auth and optional S3 export.
* **MCP over Streamable HTTP** (`/mcp`) or stdio (`vodcut-mcp`), designed for small-context
  MoE models such as Qwen4-35B-A3B behind Hermes Agent.
* **Built-in LLM auto-curator** (any OpenAI-compatible endpoint) and an **eval harness**
  (hit-rate / precision / recall @K, DSP vs DSP + LLM).

```text
 Fedora gaming PC (CLI, no daemon)                    Ubuntu homelab (Docker)
 ─────────────────────────────────                    ──────────────────────────────────────────
 vodcut submit vod.mkv                                FastAPI  ──►  SQLite (WAL)  ◄── worker pool
   │ ffprobe                                             │                         │
   │ ffmpeg → proxy.mkv (16 kHz opus + 64×36 gray 4fps)  │                         ├ faster-whisper
   ├──── POST /api/jobs/{id}/proxy ─────────────────────►│ detect.py (6 signals)   ├ Pepper renderer
   │◄─── top-K [slice_start, slice_end] ─────────────────┤                         ├ voice FX
   │ ffmpeg -c copy ×K  (seconds, ~1–2 % of the VOD)     │                         └ LLM curator ──► Basalt
   ├──── POST …/candidates/{cid}/slice  (×4 parallel) ──►│                                        (Qwen4-35B-A3B)
   ▼ PC is free                                          │
                                                         ├── /mcp  ◄── Hermes Agent (Qwen4-35B-A3B)
 vodcut pull <job> --out clips/ ◄── GET …/download ──────┘
```

## Quickstart

### 1. Server (headless Ubuntu, Docker)

```bash
git clone https://github.com/eliguzz/vodcuts.git vodcut && cd vodcut
cp .env.example .env            # set VODCUT_API_KEY, OPENAI_BASE_URL (Basalt), OPENAI_MODEL
docker compose up -d --build    # optionally: --build-arg WHISPER_PRELOAD=small.en
curl http://localhost:8000/health
# {"status":"ok","version":"0.1.0","ffmpeg":true,"rubberband":true}
```

The image is based on `python:3.11-slim-bookworm`. Debian's ffmpeg ships `libx264` and
`librubberband`, and the build fails if either is missing. The Anton font (SIL OFL) is bundled in
`assets/fonts/`. Everything persists in the `vodcut-data` volume, including the DB, proxies,
slices, renders and the Whisper model cache.

To run without Docker: `uv pip install -e '.[server,whisper]' && vodcut serve --port 8000`.

### 2. Client (Fedora gaming PC)

```bash
uv tool install -e .            # or: pipx install -e .   (needs only httpx/typer/rich/pydantic)
sudo dnf install ffmpeg-free    # stock Fedora works: the proxy encoder falls back
                                # libx264 → libopenh264 → mpeg4 automatically
export VODCUT_SERVER_URL=http://homelab.lan:8000   # or your Tailscale name
export VODCUT_API_KEY=change-me

vodcut submit ~/Videos/2026-12-14_ranked.mkv --chat chat.json --vocab "Jett, Raze, ult, clutch"
# Job 6e6b5ad4 created … Proxy: 9.8 MB … Detected 25 candidate moments … Uploaded.

vodcut status 6e6b5ad4
vodcut submit vod.mkv --auto --clips 12 --pill-color purple --wait --out ./clips   # fully automatic
vodcut pull 6e6b5ad4 --out ./clips --cleanup        # 01_insane_clutch.mp4, 02_…
```

### 3. Agent (Hermes Agent + Qwen4-35B-A3B on Basalt)

Merge [`examples/hermes_config.yaml`](examples/hermes_config.yaml) into `~/.hermes/config.yaml`.
The MCP endpoint is `http://<server>:8000/mcp` (Streamable HTTP, stateless, JSON responses) with
`Authorization: Bearer $VODCUT_API_KEY`. For stdio, install `uv tool install 'vodcut[mcp]'`
on the agent machine and run `vodcut-mcp --server http://<server>:8000`.

Typical agent run: `list_jobs → get_job_status → list_candidates → get_candidate_words ×N →
render_batch(10–12 clips) → get_job_status`, then `vodcut pull` on the PC.

## CLI

| command | purpose |
|---|---|
| `vodcut submit <video> [--server URL] [--api-key K] [--chat chat.json] [--top 25] [--auto] [--clips 10] [--pill-color purple] [--voice-fx] [--vocab "…"] [--wait] [--out ./clips] [--keep-temp]` | proxy → upload → detect → lossless slice → upload slices; optionally auto-curate and wait/download |
| `vodcut status <job>` | candidates + renders table |
| `vodcut jobs` | recent jobs |
| `vodcut pull <job> --out <dir> [--cleanup]` | download finished clips as `NN_title_slug.mp4`; `--cleanup` deletes server files |
| `vodcut render <job> <cid> [--start S] [--end E] [--title T] [--pill-color C] [--voice-fx] [--fx-mode end\|start\|both] [--fx-pitch -3] [--fx-speed 1.2]` | queue one render (slice-relative seconds) |
| `vodcut curate <job> [--clips 10] [--pill-color C] [--voice-fx]` | run the server's LLM curator on an existing job |
| `vodcut serve [--host 0.0.0.0] [--port 8000]` | run the server (API + worker + MCP) |
| `vodcut eval --dataset ds.json [--k 10] [--llm] [--report out.json]` | evaluation harness |
| `vodcut eval-export <job> --out cands.json` | export a finished job's candidates + words for evals |
| `vodcut-mcp [--server URL] [--api-key K]` | stdio MCP server, proxied to the REST API |

`--server` and `--api-key` default to `VODCUT_SERVER_URL` and `VODCUT_API_KEY`.

## MCP tools (exactly six)

| tool | returns |
|---|---|
| `list_jobs(limit=10)` | job_id, source_name, status, candidate_count, rendered_count |
| `get_job_status(job_id)` | stage, transcription progress, render statuses, a `next_step` hint |
| `list_candidates(job_id, min_score=0, limit=25)` | candidate_id, rank, score, reason, vod_timestamp_str, slice_duration_sec, transcript_text (no per-word arrays) |
| `get_candidate_words(job_id, candidate_id)` | numbered phrase lines `{n, start, end, text}`, `peak_sec` (the reaction) and `suggested_range`, all slice-relative seconds |
| `render_clip(job_id, candidate_id, start_sec?, end_sec?, title="", pill_color="purple", voice_fx=False)` | `{render_id, status: "queued", clip_start_sec, clip_end_sec}`, immediately |
| `render_batch(job_id, clips: ClipSpec[≤15])` | one `{render_id, candidate_id, status}` per clip (invalid clips are `rejected` with an error) |

Errors come back as `{"error": "..."}` with a self-correcting hint, never a traceback. For
example: *"start_sec/end_sec must be slice-relative (0.0 to 27.0s), not absolute VOD time. This
slice starts at VOD 82.0s."* or *"Candidate c07 is still transcribing (12/25 slices done). Call
get_job_status again shortly."* Advanced voice-FX knobs (edge mode, edge word count, pitch,
speed) are kept off the MCP surface. They live in server env defaults and the REST render
endpoint.

### Timebase contract

* `vod_*` fields (`vod_start_sec`, `vod_timestamp_str`) are absolute VOD positions. They are
  read-only and used only for display and evals.
* Everything you cut with is **slice-relative**: word timestamps, `get_candidate_words`,
  `render_clip`, `ClipSpec`. Here `0.0` is the first frame of the uploaded slice. Because
  stream copy snaps to the prior keyframe, the client reports the slice's real keyframe start,
  so the two timebases map exactly.
* Cut points are snapped so they never split a word. Omitting both start and end uses the
  detector window expanded to whole sentences.

## REST API

| method & path | |
|---|---|
| `GET /health` | open even when auth is enabled |
| `POST /api/jobs` | `{source_name, duration_sec, width, height, fps, whisper_prompt?}` |
| `GET /api/jobs?limit=` · `GET /api/jobs/{id}` · `GET /api/jobs/{id}/status` · `DELETE /api/jobs/{id}` | list, full state, compact status, cleanup |
| `POST /api/jobs/{id}/proxy` | multipart `proxy` (+ `chat`, `top_k`) → runs detection, returns candidates |
| `GET /api/jobs/{id}/candidates` · `GET …/candidates/{cid}/words[?include_words=true]` | |
| `POST …/candidates/{cid}/slice` | multipart `file` + `actual_start_sec` → queues transcription |
| `POST …/candidates/{cid}/skip` | mark a candidate the client could not slice/upload |
| `POST /api/jobs/{id}/auto-curate` | `{clips, pill_color, allow_voice_fx}`; deferred until transcription finishes |
| `POST /api/jobs/{id}/renders` · `POST /api/jobs/{id}/renders/batch` · `GET /api/jobs/{id}/renders` | |
| `GET /api/jobs/{id}/renders/{rid}/download` | streams the MP4 |
| `/mcp` | Streamable HTTP MCP |

Interactive docs are at `/docs`.

## Configuration (env vars)

| var | default | |
|---|---|---|
| `VODCUT_API_KEY` | *(empty)* | Bearer key for `/api` and `/mcp`. When unset, the server logs a warning and allows open access |
| `VODCUT_SERVER_URL` | `http://localhost:8000` | client and `vodcut-mcp` target |
| `VODCUT_HOST` / `VODCUT_PORT` | `0.0.0.0` / `8000` | |
| `VODCUT_DATA_DIR` | `./data` (`/data` in Docker) | DB + job files |
| `VODCUT_TTL_HOURS` | `72` | hourly GC deletes job dirs older than this; `0` disables |
| `VODCUT_MAX_TRANSCRIBE_WORKERS` / `VODCUT_MAX_RENDER_WORKERS` | `1` / `1` | |
| `VODCUT_TOP_K` | `25` | candidates per VOD |
| `VODCUT_PRE_ROLL_SEC` | `8` | lead-up added before each detected window (peaks are usually the reaction) |
| `VODCUT_SLICE_PAD_BEFORE_SEC` / `VODCUT_SLICE_PAD_AFTER_SEC` | `20` / `5` | extra slice context for the agent to extend cuts into |
| `VODCUT_CAPTION_CENTER` | `0.390625` (750/1920) | caption line centre as a fraction of height; the visible caption spans ≈691–827 px on 1920 |
| `VODCUT_FONT_PATH` | bundled Anton | font override |
| `VODCUT_OVERLAY_FPS` / `VODCUT_RENDER_CRF` / `VODCUT_RENDER_PRESET` | `30` / `20` / `veryfast` | |
| `VODCUT_VOICE_FX_EDGE_MODE` / `_EDGE_WORDS` / `_PITCH` / `_SPEED` | `end` / `2` / `-3.0` / `1.0` | voice-FX defaults |
| `WHISPER_MODEL` / `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE` | `small.en` / `cpu` / `int8` | set `cuda` only if Basalt leaves VRAM headroom |
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` | – / `sk-local` / `Qwen4-35B-A3B` | auto-curator endpoint |
| `VODCUT_S3_BUCKET` (+ `_PREFIX`, `_REGION`, `_ENDPOINT_URL`, `_URL_EXPIRY_SEC`) | *(empty)* | optional S3 export with presigned URLs (`pip install 'vodcut[s3]'`) |

## How it works

**Stage 1: detection** (`media/detect.py`). The proxy's audio and video are decoded through
ffmpeg pipes in 60 s chunks. On a 0.5 s hop the detector computes RMS dB, spectral flux, frame
difference, luminance-histogram distance, mean-luma jumps, and an optional chat rate (shifted 6 s
earlier for chat lag). Each signal is taken relative to a **rolling 120 s median**, so quiet and
loud sessions, and mid-stream volume changes, normalize themselves. Each is then robust-z-scored
(median/MAD) and soft-clipped with `tanh`. A weighted, 3 s-smoothed sum drives greedy peak
picking with `min_len=15`, `max_len=60` and `min_gap=20` (biased toward the build-up before a
peak), and every candidate carries a reason such as `loud spike (+24 dB); motion burst; chat
surge (8.2 msg/s)`.

**Stage 2: transcription** (`media/transcribe.py`). faster-whisper runs with
`word_timestamps=True`, `vad_filter=True` and an `initial_prompt` taken from `--vocab`. Stray
punctuation tokens are glued to their neighbors so a caption never shows a lone `?`.

**Captions** (`media/chunker.py`, `media/captions.py`). The chunker splits phrases at silences
over 0.45 s and at `.!?`, then runs an **exact DP** that partitions each phrase into 1–3 word,
5–18 character lines while penalizing orphans. A gap-free pass keeps the pill continuous. The
renderer rasterizes only a `width × 0.16·height` RGBA strip centered at 750/1920 of the height, so the visible caption sits in the 691–827 px band on a 1080×1920 video. Each glyph
is drawn outline-first and then filled, so letter-spaced strokes never cover neighbors. The pill
is padded outside the outline, and the active word is re-rasterized at the popped size
(0.95 → 1.035 → 1.00 with cubic easing) instead of bitmap-scaled. Frames are cached by
`(segment, active_word, anim_step)`; a 15 s 60 fps clip needs about 70 unique strips for 450
caption frames. Strips are piped at 30 fps into
`[0:v]setpts=PTS-STARTPTS[base];[1:v]setpts=PTS-STARTPTS[cap];[base][cap]overlay=0:y:eof_action=pass:shortest=1`,
and the source frame rate (e.g. 60 fps) is preserved.

**Voice FX** (`media/voice_fx.py`, off by default). In pitch-only mode, the clip WAV is
pitch-shifted once with rubberband and blended into sentence-edge windows using 40 ms crossfades.
The duration doesn't change, so nothing can desync. With `speed_factor ≠ 1`, the windows are
snapped to the video frame grid and a `trim/atrim → setpts/rubberband(tempo,pitch) → concat`
graph retimes audio and video identically. Caption words are remapped through the same
piecewise-linear `TimeMap`.

**Server** (`server/`). SQLite (WAL) is the source of truth, and in-memory asyncio queues only
dispatch work. All CPU work runs in `asyncio.to_thread`, so polling and MCP calls stay instant.
On boot, candidates stuck in `transcribing`, renders stuck in `queued`/`rendering`, and pending
curations are re-enqueued idempotently.

**Auto-curator** (`agent/auto_curator.py`) uses the official `openai` SDK against any
OpenAI-compatible base URL. It tries `json_schema`, then `json_object`, then plain text. It
strips `<think>` blocks and code fences, extracts JSON by brace matching, validates with Pydantic
and retries with the validation error. It then clamps and dedupes the picks and tops them up from
the DSP ranking if the model returns too few. It also runs standalone:
`python -m vodcut.agent.auto_curator --server URL --job ID --clips 10 [--dry-run]`.

## Evals

```jsonc
// dataset.json — paths relative to this file
{"name": "my-streams", "vods": [{
  "name": "2026-12-01 ranked",
  "proxy_path": "proxies/2026-12-01.mkv",          // or "video_path" (proxied on the fly)
  "chat_path": "chat/2026-12-01.json",             // optional
  "candidates_path": "cands/2026-12-01.json",      // from `vodcut eval-export <job>`, for --llm
  "ground_truth_clips": [{"start_sec": 4462, "end_sec": 4490, "views": 1830}]
}]}
```

`vodcut eval --dataset dataset.json --k 10 --llm --report report.json` prints:

| metric | Stage 1 (DSP) | Stage 1+2 (DSP+LLM) |
|---|---|---|
| hit_rate@K | *run on your data* | *run on your data* |
| precision@K | | |
| recall@K | | |
| latency (s) / LLM tokens in/out | | |

A prediction matches a ground-truth clip when IoU ≥ 0.25 **or** the midpoints are within
±15 s. `hit_rate@K` is computed over the top 10 ground-truth clips by views. Real Twitch viewer
clips make good ground truth.

## Development

```bash
uv venv && uv pip install -e '.[dev]'
ruff check . && ruff format --check .
pytest   # needs ffmpeg, no GPU or models
```

The MCP server uses the official `mcp` SDK ≥ 2.3, in which `FastMCP` was renamed `MCPServer`.

## License

MIT. The Anton font is © The Anton Project Authors, SIL Open Font License 1.1
(`assets/fonts/OFL.txt`).
