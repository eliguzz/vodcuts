"""LLM auto-curator (official ``openai`` SDK against any OpenAI-compatible endpoint).

Works with Basalt serving Qwen4-35B-A3B, vLLM, llama.cpp, Ollama's OpenAI shim, or OpenAI.
Local models vary in structured-output support, so the curator degrades gracefully:

1. ``response_format={"type": "json_schema", ...}``
2. ``response_format={"type": "json_object"}``
3. plain text + robust JSON extraction (``<think>`` blocks / code fences stripped)

Every reply is validated with Pydantic; on failure the validation error is fed back and the
model retries. The final selection is sanitised (known ids, clamped slice-relative ranges,
deduped) and topped up from the DSP ranking if the model returned too few clips.

Standalone use against a running server::

    python -m vodcut.agent.auto_curator --server http://homelab:8000 --job <job_id> --clips 10
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from vodcut.config import Settings, get_settings

MAX_LINES_PER_CANDIDATE = 40


class CuratedClip(BaseModel):
    candidate_id: str
    start_sec: float = Field(description="Slice-relative start, at a sentence start.")
    end_sec: float = Field(description="Slice-relative end, right after a sentence ends.")
    title: str = Field(max_length=80, description="Punchy title, <= 6 words.")
    voice_fx: bool = False


class SelectedClips(BaseModel):
    clips: list[CuratedClip]


@dataclass
class CandidateBrief:
    candidate_id: str
    rank: int
    score: float
    reason: str
    vod_start_sec: float
    slice_duration_sec: float
    core_start: float  # slice-relative detector window
    core_end: float
    lines: list[tuple[float, float, str]]
    peak_sec: float | None = None  # slice-relative reaction / strongest moment


@dataclass
class CurationResult:
    clips: list[CuratedClip]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_sec: float = 0.0
    attempts: int = 0
    mode: str = ""
    topped_up: int = 0
    errors: list[str] = field(default_factory=list)

    def to_info(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_sec": round(self.latency_sec, 2),
            "attempts": self.attempts,
            "mode": self.mode,
            "topped_up": self.topped_up,
            "selected": len(self.clips),
            "errors": self.errors[-3:],
        }


def fmt_ts(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


# ------------------------------------------------------------------------------------------
# Prompt
# ------------------------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a senior short-form video editor for vertical (9:16) gaming stream clips \
(TikTok / Shorts / Reels). You receive candidate moments found by audio/video signal peaks, each \
with a transcript split into numbered phrases with [start-end] times in seconds RELATIVE TO THE \
CANDIDATE'S SLICE (0.0 = slice start).

Pick the best distinct viral moments. For each pick:
- The detector "peak" is usually the streamer's REACTION. Viewers need the lead-up to
  understand it: start_sec = the start of a phrase 8-20 seconds BEFORE the peak, where the
  situation is set up (not on the exclamation itself).
- end_sec: just after the reaction/punchline phrase ends. Never cut mid-sentence.
- Length 20-55 seconds. Use only times inside the slice.
- title: punchy, <= 6 words, no hashtags, no emojis.
- Prefer funny, hype, clutch, rage, or surprising moments; skip dead air and menu talk.
- At most one clip per candidate_id.
{fx_rule}
Reply with ONLY a JSON object: {{"clips": [{{"candidate_id": "c01", "start_sec": 3.2, \
"end_sec": 41.0, "title": "...", "voice_fx": false}}]}}"""

FX_ALLOWED = (
    "- voice_fx: true only for comedic moments where a pitched-down sentence ending lands the "
    "joke (use sparingly, <= 1 in 4 clips)."
)
FX_DENIED = "- voice_fx must always be false."


def build_messages(briefs: list[CandidateBrief], n: int, allow_voice_fx: bool) -> list[dict]:
    blocks = []
    for b in briefs:
        head = (
            f"### {b.candidate_id} | score {b.score:.2f} | VOD {fmt_ts(b.vod_start_sec)} | "
            f"slice 0.0-{b.slice_duration_sec:.1f}s | detector window "
            f"{b.core_start:.1f}-{b.core_end:.1f}s | "
            + (f"peak {b.peak_sec:.1f}s | " if b.peak_sec is not None else "")
            + b.reason
        )
        lines = b.lines[:MAX_LINES_PER_CANDIDATE]
        body = "\n".join(f"{i}. [{s:.2f}-{e:.2f}] {t}" for i, (s, e, t) in enumerate(lines, 1))
        blocks.append(f"{head}\n{body or '(no speech)'}")
    user = (
        f"Select the best {n} clips (fewer only if there are not enough good moments).\n\n"
        + "\n\n".join(blocks)
    )
    system = SYSTEM_PROMPT.format(fx_rule=FX_ALLOWED if allow_voice_fx else FX_DENIED)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ------------------------------------------------------------------------------------------
# JSON extraction
# ------------------------------------------------------------------------------------------
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def extract_json(text: str) -> Any:
    """Best-effort JSON extraction from chatty local-model output."""
    text = _THINK.sub("", text or "").strip()
    if "<think>" in text.lower():  # unterminated reasoning block
        text = text[text.lower().rfind("</think>") + 8 :] if "</think>" in text.lower() else text
    for candidate in [*_FENCE.findall(text), text]:
        candidate = candidate.strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        for opener, closer in (("{", "}"), ("[", "]")):
            start = candidate.find(opener)
            while start != -1:
                depth, in_str, esc = 0, False, False
                for i in range(start, len(candidate)):
                    ch = candidate[i]
                    if in_str:
                        esc = (ch == "\\") and not esc
                        if ch == '"' and not esc:
                            in_str = False
                        continue
                    if ch == '"':
                        in_str = True
                    elif ch == opener:
                        depth += 1
                    elif ch == closer:
                        depth -= 1
                        if depth == 0:
                            try:
                                return json.loads(candidate[start : i + 1])
                            except json.JSONDecodeError:
                                break
                start = candidate.find(opener, start + 1)
    raise ValueError("no JSON object found in model output")


def parse_selection(text: str) -> SelectedClips:
    data = extract_json(text)
    if isinstance(data, list):
        data = {"clips": data}
    return SelectedClips.model_validate(data)


# ------------------------------------------------------------------------------------------
# Sanitisation
# ------------------------------------------------------------------------------------------
def sanitize(
    selected: SelectedClips,
    briefs: list[CandidateBrief],
    n: int,
    allow_voice_fx: bool,
    min_len: float = 5.0,
) -> tuple[list[CuratedClip], int]:
    by_id = {b.candidate_id: b for b in briefs}
    out: list[CuratedClip] = []
    seen: set[str] = set()
    for c in selected.clips:
        b = by_id.get(c.candidate_id.strip())
        if b is None or b.candidate_id in seen:
            continue
        start = max(0.0, min(c.start_sec, b.slice_duration_sec))
        end = max(0.0, min(c.end_sec, b.slice_duration_sec))
        if end - start < min_len:  # nonsense range → fall back to the detector window
            start, end = b.core_start, b.core_end
        out.append(
            CuratedClip(
                candidate_id=b.candidate_id,
                start_sec=round(start, 2),
                end_sec=round(end, 2),
                title=c.title.strip()[:80],
                voice_fx=bool(c.voice_fx and allow_voice_fx),
            )
        )
        seen.add(b.candidate_id)
        if len(out) >= n:
            break
    topped = 0
    for b in sorted(briefs, key=lambda x: -x.score):
        if len(out) >= n:
            break
        if b.candidate_id in seen or not b.lines:
            continue
        out.append(
            CuratedClip(
                candidate_id=b.candidate_id,
                start_sec=round(b.core_start, 2),
                end_sec=round(b.core_end, 2),
                title="",
            )
        )
        seen.add(b.candidate_id)
        topped += 1
    return out, topped


# ------------------------------------------------------------------------------------------
# Curator
# ------------------------------------------------------------------------------------------
class AutoCurator:
    def __init__(self, settings: Settings | None = None, client: Any = None) -> None:
        self.settings = settings or get_settings()
        self.model = self.settings.openai_model
        if client is None:
            from openai import OpenAI

            client = OpenAI(
                base_url=self.settings.openai_base_url,
                api_key=self.settings.openai_api_key or "sk-local",
                timeout=self.settings.openai_timeout_sec,
                max_retries=1,
            )
        self.client = client
        self._modes = ["json_schema", "json_object", "text"]

    def _response_format(self, mode: str) -> dict[str, Any] | None:
        if mode == "json_schema":
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": "SelectedClips",
                    "schema": SelectedClips.model_json_schema(),
                },
            }
        if mode == "json_object":
            return {"type": "json_object"}
        return None

    def _complete(self, messages: list[dict], result: CurationResult) -> str:
        last_exc: Exception | None = None
        while self._modes:
            mode = self._modes[0]
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": self.settings.llm_temperature,
            }
            rf = self._response_format(mode)
            if rf:
                kwargs["response_format"] = rf
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except Exception as exc:  # unsupported response_format → degrade
                status = getattr(exc, "status_code", None)
                if mode != "text" and status in (400, 404, 415, 422, 500, 501):
                    result.errors.append(f"{mode} unsupported: {str(exc)[:160]}")
                    self._modes.pop(0)
                    last_exc = exc
                    continue
                raise
            result.mode = mode
            usage = getattr(resp, "usage", None)
            if usage is not None:
                result.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                result.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
            return resp.choices[0].message.content or ""
        raise RuntimeError(f"LLM request failed in every mode: {last_exc}")

    def curate(
        self,
        briefs: list[CandidateBrief],
        n: int = 10,
        allow_voice_fx: bool = False,
        max_retries: int = 2,
    ) -> CurationResult:
        result = CurationResult(clips=[])
        usable = [b for b in briefs if b.slice_duration_sec > 0]
        if not usable:
            return result
        messages = build_messages(usable, n, allow_voice_fx)
        t0 = time.monotonic()
        selected: SelectedClips | None = None
        for _attempt in range(max_retries + 1):
            result.attempts += 1
            text = self._complete(messages, result)
            try:
                selected = parse_selection(text)
                break
            except (ValueError, ValidationError) as exc:
                err = str(exc)[:600]
                result.errors.append(err)
                messages = [
                    *messages,
                    {"role": "assistant", "content": text[-4000:]},
                    {
                        "role": "user",
                        "content": "That reply was not valid. Error: "
                        f"{err}\nReturn ONLY the JSON object with a 'clips' array.",
                    },
                ]
        result.latency_sec = time.monotonic() - t0
        result.clips, result.topped_up = sanitize(
            selected or SelectedClips(clips=[]), usable, n, allow_voice_fx
        )
        return result


# ------------------------------------------------------------------------------------------
# Standalone CLI (talks to a vodcut server over REST)
# ------------------------------------------------------------------------------------------
def briefs_from_api(
    job: dict[str, Any], words_by_id: dict[str, dict[str, Any]]
) -> list[CandidateBrief]:
    out = []
    for c in job.get("candidates", []):
        w = words_by_id.get(c["candidate_id"])
        if not w:
            continue
        out.append(
            CandidateBrief(
                candidate_id=c["candidate_id"],
                rank=c["rank"],
                score=c["score"],
                reason=c["reason"],
                vod_start_sec=c["vod_start_sec"],
                slice_duration_sec=w["slice_duration_sec"],
                core_start=w["detector_window"][0],
                core_end=w["detector_window"][1],
                lines=[(ln["start"], ln["end"], ln["text"]) for ln in w["lines"]],
                peak_sec=w.get("peak_sec"),
            )
        )
    return out


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - thin network wrapper
    import httpx

    p = argparse.ArgumentParser(description="Curate a vodcut job with an OpenAI-compatible LLM.")
    p.add_argument("--server", default=get_settings().server_url)
    p.add_argument("--api-key", default=get_settings().api_key)
    p.add_argument("--job", required=True)
    p.add_argument("--clips", type=int, default=10)
    p.add_argument("--pill-color", default="purple")
    p.add_argument("--voice-fx", action="store_true", help="allow the model to enable voice FX")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    headers = {"Authorization": f"Bearer {a.api_key}"} if a.api_key else {}
    with httpx.Client(base_url=a.server, headers=headers, timeout=60) as http:
        job = http.get(f"/api/jobs/{a.job}").raise_for_status().json()
        words = {}
        for c in job["candidates"]:
            if c["status"] == "transcribed":
                words[c["candidate_id"]] = (
                    http.get(f"/api/jobs/{a.job}/candidates/{c['candidate_id']}/words")
                    .raise_for_status()
                    .json()
                )
        result = AutoCurator().curate(briefs_from_api(job, words), a.clips, a.voice_fx)
        print(json.dumps(result.to_info(), indent=2))
        for c in result.clips:
            print(
                f"{c.candidate_id} {c.start_sec:7.2f}-{c.end_sec:7.2f}  fx={c.voice_fx}  {c.title}"
            )
        if not a.dry_run and result.clips:
            body = {"clips": [{**c.model_dump(), "pill_color": a.pill_color} for c in result.clips]}
            print(
                http.post(f"/api/jobs/{a.job}/renders/batch", json=body).raise_for_status().json()
            )


if __name__ == "__main__":  # pragma: no cover
    main()
