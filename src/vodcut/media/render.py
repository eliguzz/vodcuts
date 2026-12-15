"""Final clip render: frame-accurate trim + optional voice FX + Pepper captions, one ffmpeg pass."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from vodcut.media.captions import CaptionRenderer
from vodcut.media.chunker import chunk_words, split_phrases
from vodcut.media.ffmpeg import extract_wav, mux_and_overlay, probe
from vodcut.media.voice_fx import (
    TimeMap,
    apply_pitch_fx,
    fx_windows,
    remap_words,
    snap_windows,
    speed_filtergraph,
)
from vodcut.models import CaptionStyle, RenderConfig, WordTimestamp, resolve_pill_color

AUDIO_SR = 48000
MIN_CLIP_SEC = 1.0


@dataclass
class RenderResult:
    out_path: Path
    clip_start: float
    clip_end: float
    output_duration: float
    caption_frames: int
    cache_hits: int
    cache_misses: int
    fx_windows: list[tuple[float, float]] = field(default_factory=list)
    caption_words: list[WordTimestamp] = field(default_factory=list)


# ------------------------------------------------------------------------------------------
# Range helpers (slice-relative)
# ------------------------------------------------------------------------------------------
def words_in_range(words: Sequence[WordTimestamp], start: float, end: float) -> list[WordTimestamp]:
    """Words overlapping [start, end], shifted to clip time and clamped to the clip."""
    out = []
    for w in words:
        if w.end <= start or w.start >= end:
            continue
        mid = (w.start + w.end) / 2
        if mid < start or mid > end:  # mostly outside: drop rather than show a half word
            continue
        out.append(
            WordTimestamp(
                word=w.word,
                start=max(0.0, w.start - start),
                end=min(end - start, w.end - start),
                prob=w.prob,
            )
        )
    return out


def snap_range(
    words: Sequence[WordTimestamp],
    start: float,
    end: float,
    slice_duration: float,
    lead: float = 0.12,
    tail: float = 0.30,
) -> tuple[float, float]:
    """Nudge cut points so they never split a word.

    * start: if it lands inside (or just before) the first word ending after it, move it to
      ``word.start - lead`` — but never into the previous word.
    * end: take the *last* word starting before it; if the cut is inside that word or within
      ``tail`` after it, move it to ``word.end + tail`` — but never into the next word.
    """
    first = next((i for i, w in enumerate(words) if w.end > start), None)
    if first is not None and words[first].start - lead < start:
        prev_end = words[first - 1].end + 0.02 if first > 0 else 0.0
        start = max(words[first].start - lead, min(prev_end, words[first].start))
    last = None
    for i, w in enumerate(words):
        if w.start < end:
            last = i
        else:
            break
    if last is not None and end < words[last].end + tail:
        w = words[last]
        nxt = words[last + 1].start - 0.02 if last + 1 < len(words) else slice_duration
        end = max(end, min(w.end + tail, max(w.end, nxt)))
    start = max(0.0, start)
    end = min(slice_duration, end)
    return start, end


def sentence_range(
    words: Sequence[WordTimestamp], start: float, end: float, slice_duration: float
) -> tuple[float, float]:
    """Expand [start, end] outwards to the enclosing phrase/sentence boundaries."""
    phrases = split_phrases(list(words))
    for p in phrases:
        if p[0].start <= start <= p[-1].end:
            start = p[0].start
        if p[0].start <= end <= p[-1].end:
            end = p[-1].end
    return snap_range(words, start, end, slice_duration)


def resolve_range(
    words: Sequence[WordTimestamp],
    slice_duration: float,
    start: float | None,
    end: float | None,
    default_start: float,
    default_end: float,
    snap: bool = True,
) -> tuple[float, float]:
    if start is None and end is None:
        s, e = sentence_range(words, default_start, default_end, slice_duration)
    else:
        s = default_start if start is None else start
        e = default_end if end is None else end
        if snap:
            s, e = snap_range(words, s, e, slice_duration)
    s = max(0.0, min(s, slice_duration - MIN_CLIP_SEC))
    e = min(slice_duration, max(e, s + MIN_CLIP_SEC))
    return round(s, 3), round(e, 3)


# ------------------------------------------------------------------------------------------
# Render
# ------------------------------------------------------------------------------------------
def render_clip(
    slice_path: str | Path,
    out_path: str | Path,
    words: Sequence[WordTimestamp],
    start: float,
    end: float,
    config: RenderConfig | None = None,
    style: CaptionStyle | None = None,
) -> RenderResult:
    """Render ``slice[start:end]`` (slice-relative seconds) to a captioned 9:16 H.264/AAC MP4."""
    config = config or RenderConfig()
    out_path = Path(out_path)
    info = probe(slice_path)
    end = min(end, info.duration) if info.duration else end
    if end - start < 0.2:
        raise ValueError(f"clip range too short: {start:.2f}-{end:.2f}s")
    dur = end - start
    fps = info.fps or 30.0
    clip_words = words_in_range(words, start, end)
    fx = config.voice_fx
    style = (style or CaptionStyle()).model_copy(
        update={
            "pill_color": resolve_pill_color(config.pill_color),
            "vertical_offset": config.caption_center,
        }
    )

    inputs: list[str] = ["-ss", f"{start:.6f}", "-t", f"{dur:.6f}", "-i", str(slice_path)]
    n_inputs = 1
    windows: list[tuple[float, float]] = []
    cap_words = clip_words
    out_dur = dur
    graph: list[str] = []

    with tempfile.TemporaryDirectory(prefix="vodcut-render-") as tmp:
        use_fx = fx.enabled and bool(clip_words) and info.has_audio
        if use_fx:
            windows = fx_windows(clip_words, fx, dur)
        if use_fx and windows and abs(fx.speed_factor - 1.0) > 1e-6:
            windows = snap_windows(windows, fps, dur)
            tmap = TimeMap.from_windows(windows, dur, fx.speed_factor)
            graph.append(
                speed_filtergraph(tmap, semitones=fx.pitch_semitones, sample_rate=AUDIO_SR, fps=fps)
            )
            cap_words = remap_words(clip_words, tmap)
            out_dur = tmap.duration
            audio_label = "aout"
        else:
            graph.append("[0:v]setpts=PTS-STARTPTS[base]")
            if use_fx and windows:
                dry = Path(tmp) / "dry.wav"
                wet = Path(tmp) / "fx.wav"
                extract_wav(slice_path, dry, start=start, duration=dur, sample_rate=AUDIO_SR)
                apply_pitch_fx(dry, wet, windows, fx.pitch_semitones, fx.crossfade_sec)
                inputs += ["-i", str(wet)]
                n_inputs += 1
                graph.append("[1:a]asetpts=PTS-STARTPTS[aout]")
            elif info.has_audio:
                graph.append(f"[0:a]aresample={AUDIO_SR},asetpts=PTS-STARTPTS[aout]")
            audio_label = "aout"
        if not info.has_audio:  # always emit an AAC track
            inputs += [
                "-f",
                "lavfi",
                "-t",
                f"{out_dur:.6f}",
                "-i",
                f"anullsrc=r={AUDIO_SR}:cl=stereo",
            ]
            graph.append(f"[{n_inputs}:a]asetpts=PTS-STARTPTS[aout]")
            n_inputs += 1
            audio_label = "aout"

        segments = chunk_words(cap_words)
        renderer = CaptionRenderer(
            segments, info.width, info.height, style=style, fps=config.overlay_fps
        )
        cap_idx = n_inputs
        even = (
            ""
            if info.width % 2 == 0 and info.height % 2 == 0
            else ",scale=trunc(iw/2)*2:trunc(ih/2)*2"
        )
        graph.append(f"[{cap_idx}:v]setpts=PTS-STARTPTS[cap]")
        graph.append(
            f"[base][cap]overlay=0:{renderer.y_offset}:eof_action=pass:shortest=1"
            f"{even},format=yuv420p[vout]"
        )
        mux_and_overlay(
            input_args=inputs,
            filter_complex=";".join(graph),
            maps=["[vout]", f"[{audio_label}]"],
            out_path=out_path,
            frames=renderer.iter_frames(out_dur),
            strip_size=(renderer.width, renderer.strip_height),
            overlay_fps=config.overlay_fps,
            crf=config.crf,
            preset=config.preset,
        )
    return RenderResult(
        out_path=out_path,
        clip_start=start,
        clip_end=end,
        output_duration=out_dur,
        caption_frames=renderer.frame_count(out_dur),
        cache_hits=renderer.cache_hits,
        cache_misses=renderer.cache_misses,
        fx_windows=windows,
        caption_words=cap_words,
    )
