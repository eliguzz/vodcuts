"""Optional sentence-edge voice FX (pitch-down, optional micro speed-up). OFF by default.

Two sync-safe strategies:

* **Pitch-only (``speed_factor == 1``, default)** – the whole clip WAV is pitch-shifted once
  (time-preserving rubberband), then blended into the original with 40 ms crossfaded gain
  envelopes around each edge window. Duration is bit-identical → captions cannot drift.
* **Speed-up (``speed_factor != 1``)** – windows are snapped to the source frame grid and an
  FFmpeg ``trim/atrim → setpts/rubberband(tempo,pitch) → concat`` filtergraph retimes both
  audio and video identically. Word timestamps are remapped through the *same* piecewise-linear
  :class:`TimeMap` before captions are rendered.
"""

from __future__ import annotations

import bisect
import tempfile
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vodcut.media.chunker import split_phrases
from vodcut.media.ffmpeg import pitch_shift_wav, tempo_pitch_filter
from vodcut.models import VoiceFxConfig, WordTimestamp

Window = tuple[float, float]


# ------------------------------------------------------------------------------------------
# Window detection
# ------------------------------------------------------------------------------------------
def fx_windows(
    words: Sequence[WordTimestamp],
    cfg: VoiceFxConfig,
    clip_duration: float,
    lead: float = 0.03,
    tail: float = 0.10,
) -> list[Window]:
    """Sentence-edge windows (clip-relative seconds), merged and clamped."""
    if not words:
        return []
    raw: list[Window] = []
    for phrase in split_phrases(list(words), cfg.gap_split_sec):
        k = min(cfg.edge_words, len(phrase))
        if cfg.edge_mode in ("end", "both"):
            edge = phrase[-k:]
            raw.append((edge[0].start - lead, edge[-1].end + tail))
        if cfg.edge_mode in ("start", "both"):
            edge = phrase[:k]
            raw.append((edge[0].start - lead, edge[-1].end + tail))
    return merge_windows(raw, clip_duration)


def merge_windows(windows: Sequence[Window], duration: float, join: float = 0.05) -> list[Window]:
    clamped = sorted((max(0.0, a), min(duration, b)) for a, b in windows if b > a)
    out: list[Window] = []
    for a, b in clamped:
        if b - a <= 1e-3:
            continue
        if out and a <= out[-1][1] + join:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def snap_windows(windows: Sequence[Window], fps: float, duration: float) -> list[Window]:
    """Snap edges to the video frame grid so video trims are exact (no per-segment drift)."""
    if fps <= 0:
        return list(windows)
    snapped = [(round(a * fps) / fps, round(b * fps) / fps) for a, b in windows]
    return merge_windows([(a, b) for a, b in snapped if b - a >= 1.0 / fps], duration, join=0.0)


# ------------------------------------------------------------------------------------------
# Time map
# ------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TimeMap:
    """Piecewise-linear map from source (clip) time to output time."""

    src_starts: tuple[float, ...]
    src_ends: tuple[float, ...]
    dst_starts: tuple[float, ...]
    rates: tuple[float, ...]

    @classmethod
    def identity(cls, duration: float) -> TimeMap:
        return cls((0.0,), (duration,), (0.0,), (1.0,))

    @classmethod
    def from_windows(cls, windows: Sequence[Window], duration: float, speed: float) -> TimeMap:
        pieces: list[tuple[float, float, float]] = []
        cursor = 0.0
        for a, b in windows:
            if a > cursor:
                pieces.append((cursor, a, 1.0))
            pieces.append((a, b, speed))
            cursor = b
        if cursor < duration:
            pieces.append((cursor, duration, 1.0))
        dst, starts, ends, rates = [], [], [], []
        t = 0.0
        for a, b, r in pieces:
            starts.append(a)
            ends.append(b)
            rates.append(r)
            dst.append(t)
            t += (b - a) / r
        return cls(tuple(starts), tuple(ends), tuple(dst), tuple(rates))

    @property
    def duration(self) -> float:
        return self.dst_starts[-1] + (self.src_ends[-1] - self.src_starts[-1]) / self.rates[-1]

    def map(self, t: float) -> float:
        i = max(0, bisect.bisect_right(self.src_starts, t) - 1)
        return self.dst_starts[i] + (t - self.src_starts[i]) / self.rates[i]

    @property
    def pieces(self) -> list[tuple[float, float, float]]:
        return list(zip(self.src_starts, self.src_ends, self.rates, strict=True))


def remap_words(words: Sequence[WordTimestamp], tmap: TimeMap) -> list[WordTimestamp]:
    return [
        WordTimestamp(word=w.word, start=tmap.map(w.start), end=tmap.map(w.end), prob=w.prob)
        for w in words
    ]


# ------------------------------------------------------------------------------------------
# Pitch-only (time-preserving) path
# ------------------------------------------------------------------------------------------
def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr, ch, n = wf.getframerate(), wf.getnchannels(), wf.getnframes()
        data = np.frombuffer(wf.readframes(n), dtype=np.int16).reshape(-1, ch)
    return data.astype(np.float32) / 32768.0, sr


def write_wav(path: str | Path, samples: np.ndarray, sr: int) -> None:
    if samples.ndim == 1:
        samples = samples[:, None]
    pcm = np.clip(samples * 32768.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(pcm.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def fx_envelope(n: int, sr: int, windows: Sequence[Window], crossfade: float) -> np.ndarray:
    """Gain curve in [0, 1]: 1 inside windows, linear ``crossfade`` ramps centred on edges."""
    t = np.arange(n, dtype=np.float64) / sr
    env = np.zeros(n, dtype=np.float32)
    h = max(crossfade, 1e-4) / 2
    for a, b in windows:
        xp = [a - h, a + h, max(a + h, b - h), max(a + h, b - h) + 2 * h]
        lo = max(0, int((a - h) * sr))
        hi = min(n, int((xp[-1]) * sr) + 1)
        if hi > lo:
            env[lo:hi] = np.maximum(env[lo:hi], np.interp(t[lo:hi], xp, [0, 1, 1, 0]))
    return env


def apply_pitch_fx(
    wav_in: str | Path,
    wav_out: str | Path,
    windows: Sequence[Window],
    semitones: float,
    crossfade: float = 0.04,
) -> Path:
    """Blend a pitch-shifted copy into ``windows`` with crossfades. Output length == input."""
    dry, sr = read_wav(wav_in)
    if not windows or semitones == 0:
        write_wav(wav_out, dry, sr)
        return Path(wav_out)
    with tempfile.TemporaryDirectory(prefix="vodcut-fx-") as tmp:
        shifted_path = Path(tmp) / "shifted.wav"
        pitch_shift_wav(wav_in, shifted_path, semitones, sr)
        wet, _ = read_wav(shifted_path)
    if wet.shape[1] != dry.shape[1]:
        wet = np.repeat(wet[:, :1], dry.shape[1], axis=1)
    if len(wet) < len(dry):
        wet = np.vstack([wet, np.zeros((len(dry) - len(wet), dry.shape[1]), np.float32)])
    wet = wet[: len(dry)]
    env = fx_envelope(len(dry), sr, windows, crossfade)[:, None]
    write_wav(wav_out, dry * (1.0 - env) + wet * env, sr)
    return Path(wav_out)


# ------------------------------------------------------------------------------------------
# Speed-up (retiming) path
# ------------------------------------------------------------------------------------------
def speed_filtergraph(
    tmap: TimeMap,
    *,
    semitones: float,
    sample_rate: int,
    fps: float,
    video_in: str = "0:v",
    audio_in: str = "0:a",
    has_audio: bool = True,
    v_out: str = "base",
    a_out: str = "aout",
) -> str:
    """Build ``trim → retime → concat`` producing ``[v_out]`` and ``[a_out]``."""
    pieces = tmap.pieces
    n = len(pieces)
    parts: list[str] = []
    parts.append(
        f"[{video_in}]setpts=PTS-STARTPTS,split={n}" + "".join(f"[vs{i}]" for i in range(n))
    )
    if has_audio:
        parts.append(
            f"[{audio_in}]aresample={sample_rate},asetpts=PTS-STARTPTS,asplit={n}"
            + "".join(f"[as{i}]" for i in range(n))
        )
    concat_in = []
    for i, (a, b, r) in enumerate(pieces):
        v = f"[vs{i}]trim=start={a:.6f}:end={b:.6f},setpts=(PTS-STARTPTS)/{r:.6f}[v{i}]"
        parts.append(v)
        if has_audio:
            af = f"[as{i}]atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS"
            if abs(r - 1.0) > 1e-6:
                af += "," + tempo_pitch_filter(r, semitones, sample_rate)
            # pad/trim to the exact mapped length so A and V segments match sample-accurately
            af += f",apad,atrim=end={(b - a) / r:.6f}[a{i}]"
            parts.append(af)
            concat_in.append(f"[v{i}][a{i}]")
        else:
            concat_in.append(f"[v{i}]")
    parts.append(
        "".join(concat_in)
        + f"concat=n={n}:v=1:a={1 if has_audio else 0}"
        + ("[vcat][acat]" if has_audio else "[vcat]")
    )
    parts.append(f"[vcat]fps={fps:g},setpts=PTS-STARTPTS[{v_out}]")
    if has_audio:
        parts.append(f"[acat]asetpts=PTS-STARTPTS[{a_out}]")
    return ";".join(parts)
