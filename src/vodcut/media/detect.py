"""Stage 1: multi-signal DSP highlight detection on the analysis proxy.

Six canonical signals on a 0.5 s hop grid, computed with streaming NumPy (audio and video are
decoded through ffmpeg pipes in 60 s chunks, so a 4 h proxy never sits in memory as PCM):

=========== ===============================================================================
loudness    RMS dB relative to a rolling 120 s baseline (loud & quiet sessions auto-normalise)
transients  spectral flux (shots, yells, laughter bursts)
motion      mean absolute frame difference on the 64×36 gray proxy
cuts        16-bin luminance-histogram distance (hard scene changes)
flash       sudden mean-luminance jumps
chat        optional TwitchDownloader JSON message-rate burst (lag-compensated)
=========== ===============================================================================

Each signal is made relative to its rolling-median baseline and robust-scaled (median/MAD) to
[0, 1]; a weighted, smoothed combination drives greedy peak picking with
``min_len`` / ``max_len`` / ``min_gap`` constraints.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vodcut.media.ffmpeg import ffmpeg_bin, probe
from vodcut.models import DetectedCandidate

SIGNALS = ("loudness", "transients", "motion", "cuts", "flash", "chat")
DEFAULT_WEIGHTS = {
    "loudness": 0.30,
    "transients": 0.20,
    "motion": 0.15,
    "cuts": 0.10,
    "flash": 0.10,
    "chat": 0.25,
}


@dataclass
class DetectParams:
    hop_sec: float = 0.5
    top_k: int = 25
    min_len: float = 15.0
    max_len: float = 60.0
    min_gap: float = 20.0
    pre_roll_sec: float = 8.0  # lead-up context added before the detected window
    slice_pad_before_sec: float = 20.0
    slice_pad_after_sec: float = 5.0
    baseline_sec: float = 120.0
    smooth_sec: float = 3.0
    chat_lag_sec: float = 6.0
    expand_threshold: float = 0.5
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))


@dataclass
class SignalSet:
    hop_sec: float
    duration: float
    norm: dict[str, np.ndarray]  # each in [0, 1], length n_hops
    raw: dict[str, np.ndarray]  # human-unit companions (dB over baseline, msg/s, ...)

    @property
    def n(self) -> int:
        return int(np.ceil(self.duration / self.hop_sec))


# ------------------------------------------------------------------------------------------
# Numeric helpers
# ------------------------------------------------------------------------------------------
def rolling_mean(x: np.ndarray, win: int) -> np.ndarray:
    """Centered moving average with edge renormalisation (O(n))."""
    if len(x) == 0 or win <= 1:
        return x.astype(np.float64, copy=True)
    win = min(win, len(x))
    c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    half = win // 2
    idx = np.arange(len(x))
    lo = np.clip(idx - half, 0, len(x))
    hi = np.clip(idx - half + win, 0, len(x))
    return (c[hi] - c[lo]) / np.maximum(hi - lo, 1)


def rolling_median(x: np.ndarray, win: int, chunk: int = 4096) -> np.ndarray:
    """Exact centered rolling median (robust to step changes in session level).

    Computed in chunks of window views so memory stays bounded (~chunk·win floats).
    """
    n = len(x)
    if n == 0 or win <= 1:
        return x.astype(np.float64, copy=True)
    win = min(win, n)
    half = win // 2
    padded = np.pad(x.astype(np.float64), (half, win - half - 1), mode="edge")
    view = np.lib.stride_tricks.sliding_window_view(padded, win)
    out = np.empty(n, dtype=np.float64)
    for lo in range(0, n, chunk):
        out[lo : lo + chunk] = np.median(view[lo : lo + chunk], axis=1)
    return out


def robust_unit(rel: np.ndarray, z_scale: float = 6.0) -> np.ndarray:
    """Map positive excursions of a baseline-relative signal to [0, 1).

    Uses a median/MAD z-score and a soft ``tanh(z / z_scale)`` knee, so ordinary noise
    (z ≈ 2–3) stays low while medium and huge events remain distinguishable.
    """
    if len(rel) == 0:
        return rel
    med = np.median(rel)
    mad = np.median(np.abs(rel - med)) * 1.4826
    scale = mad if mad > 1e-9 else (np.std(rel) or 1.0)
    z = np.maximum((rel - med) / scale, 0.0)
    return np.tanh(z / z_scale)


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.zeros(n - len(x), dtype=x.dtype)])


# ------------------------------------------------------------------------------------------
# Streaming decoders
# ------------------------------------------------------------------------------------------
def _audio_features(path: Path, hop_sec: float, sr: int = 16000) -> tuple[np.ndarray, np.ndarray]:
    """Per-hop RMS (dBFS) and spectral-flux maxima, streamed in 60 s chunks."""
    hop = int(sr * hop_sec)
    n_fft, step = 512, 256
    window = np.hanning(n_fft).astype(np.float32)
    cmd = [
        ffmpeg_bin(), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
    ]  # fmt: skip
    rms_db: list[np.ndarray] = []
    flux_hops: list[np.ndarray] = []
    chunk_samples = hop * 120
    carry = np.zeros(0, dtype=np.float32)  # samples not yet forming a full hop
    tail = np.zeros(n_fft - step, dtype=np.float32)  # STFT continuity
    prev_mag: np.ndarray | None = None
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    try:
        while True:
            buf = proc.stdout.read(chunk_samples * 4)
            if not buf:
                break
            data = np.frombuffer(buf[: len(buf) // 4 * 4], dtype=np.float32)
            data = np.concatenate([carry, data])
            usable = (len(data) // hop) * hop
            block, carry = data[:usable], data[usable:]
            if usable == 0:
                continue
            hops = block.reshape(-1, hop)
            rms = np.sqrt(np.mean(hops.astype(np.float64) ** 2, axis=1) + 1e-12)
            rms_db.append(20 * np.log10(rms + 1e-9))
            # Spectral flux on 512/256 frames; frames are assigned to hops by centre sample.
            ext = np.concatenate([tail, block])
            frames = np.lib.stride_tricks.sliding_window_view(ext, n_fft)[::step]
            mag = np.log1p(10.0 * np.abs(np.fft.rfft(frames * window, axis=1)))
            prev = mag[:1] if prev_mag is None else prev_mag[None, :]
            diff = np.diff(np.vstack([prev, mag]), axis=0)
            flux = np.maximum(diff, 0).sum(axis=1)
            prev_mag = mag[-1]
            centres = np.arange(len(frames)) * step + n_fft // 2 - len(tail)
            hop_idx = np.clip(centres // hop, 0, len(hops) - 1)
            per_hop = np.zeros(len(hops))
            np.maximum.at(per_hop, hop_idx, flux)
            flux_hops.append(per_hop)
            tail = block[-(n_fft - step) :]
    finally:
        proc.stdout.close()
        proc.wait()
    if carry.size:
        rms_db.append(np.array([20 * np.log10(np.sqrt(np.mean(carry**2) + 1e-12) + 1e-9)]))
        flux_hops.append(np.array([0.0]))
    if not rms_db:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(rms_db), np.concatenate(flux_hops)


def _video_features(
    path: Path, hop_sec: float, w: int = 64, h: int = 36, fps: int = 4
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-hop motion (mean |Δ|), cut (histogram distance) and flash (|Δ mean luma|)."""
    cmd = [
        ffmpeg_bin(), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-an", "-vf", f"fps={fps},scale={w}:{h}:flags=area,format=gray",
        "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
    ]  # fmt: skip
    fsize = w * h
    per_chunk = fps * 60
    motion: list[float] = []
    cuts: list[float] = []
    flash: list[float] = []
    prev: np.ndarray | None = None
    prev_hist: np.ndarray | None = None
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    try:
        while True:
            buf = proc.stdout.read(fsize * per_chunk)
            if not buf:
                break
            n = len(buf) // fsize
            if n == 0:  # truncated last frame
                break
            frames = np.frombuffer(buf[: n * fsize], dtype=np.uint8).reshape(n, fsize)
            frames = frames.astype(np.float32)
            hist = np.stack([np.bincount(f.astype(np.int32) >> 4, minlength=16) for f in frames])
            hist = hist / fsize
            seq = frames if prev is None else np.vstack([prev[None], frames])
            hseq = hist if prev_hist is None else np.vstack([prev_hist[None], hist])
            d = np.abs(np.diff(seq, axis=0)).mean(axis=1) / 255.0
            lum = seq.mean(axis=1) / 255.0
            dl = np.abs(np.diff(lum))
            hd = 0.5 * np.abs(np.diff(hseq, axis=0)).sum(axis=1)
            if prev is None:  # first frame has no predecessor
                d, dl, hd = np.r_[0.0, d], np.r_[0.0, dl], np.r_[0.0, hd]
            motion.extend(d.tolist())
            flash.extend(dl.tolist())
            cuts.extend(hd.tolist())
            prev, prev_hist = frames[-1], hist[-1]
    finally:
        proc.stdout.close()
        proc.wait()
    per_hop = max(1, round(hop_sec * fps))

    def agg(x: list[float]) -> np.ndarray:
        a = np.asarray(x, dtype=np.float64)
        if a.size == 0:
            return a
        pad = (-len(a)) % per_hop
        a = np.concatenate([a, np.zeros(pad)])
        return a.reshape(-1, per_hop).max(axis=1)

    return agg(motion), agg(cuts), agg(flash)


def load_chat_offsets(path: str | Path) -> np.ndarray:
    """Message offsets (s) from TwitchDownloader JSON (or a bare list of offsets/dicts)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("comments", []) if isinstance(data, dict) else data
    out: list[float] = []
    for it in items:
        if isinstance(it, int | float):
            out.append(float(it))
        elif isinstance(it, dict):
            for key in ("content_offset_seconds", "offset", "time", "t"):
                if key in it:
                    out.append(float(it[key]))
                    break
    return np.asarray(sorted(out), dtype=np.float64)


# ------------------------------------------------------------------------------------------
# Signal assembly
# ------------------------------------------------------------------------------------------
def build_signals(
    duration: float,
    params: DetectParams,
    *,
    rms_db: np.ndarray | None = None,
    flux: np.ndarray | None = None,
    motion: np.ndarray | None = None,
    cuts: np.ndarray | None = None,
    flash: np.ndarray | None = None,
    chat_offsets: np.ndarray | None = None,
) -> SignalSet:
    """Turn raw per-hop features into baseline-relative, [0, 1]-normalised signals."""
    hop = params.hop_sec
    n = max(1, int(np.ceil(duration / hop)))
    base_win = max(3, int(params.baseline_sec / hop))
    norm: dict[str, np.ndarray] = {}
    raw: dict[str, np.ndarray] = {}

    if rms_db is not None and rms_db.size:
        x = _fit(rms_db, n)
        silent = x < -80
        x = np.where(silent, np.median(x[~silent]) if (~silent).any() else -80.0, x)
        rel = x - rolling_median(x, base_win)
        raw["loudness"] = rel
        norm["loudness"] = robust_unit(rel)
    if flux is not None and flux.size:
        x = np.log1p(_fit(flux, n))
        rel = x - rolling_median(x, base_win)
        raw["transients"] = rel
        norm["transients"] = robust_unit(rel)
    for name, arr in (("motion", motion), ("cuts", cuts), ("flash", flash)):
        if arr is not None and arr.size:
            x = _fit(arr, n)
            rel = x - rolling_median(x, base_win)
            raw[name] = x
            norm[name] = robust_unit(rel)
    if chat_offsets is not None and chat_offsets.size:
        shifted = chat_offsets - params.chat_lag_sec  # chat reacts a few seconds late
        shifted = shifted[(shifted >= 0) & (shifted < duration)]
        idx = np.clip((shifted / hop).astype(int), 0, n - 1)
        counts = np.bincount(idx, minlength=n)[:n].astype(float)
        rate = rolling_mean(counts, max(1, int(5.0 / hop))) / hop  # msgs/sec over 5 s
        rel = rate - rolling_median(rate, base_win)
        raw["chat"] = rate
        norm["chat"] = robust_unit(rel, z_scale=4.0)
    return SignalSet(hop_sec=hop, duration=duration, norm=norm, raw=raw)


def compute_signals(
    proxy_path: str | Path,
    duration: float | None = None,
    chat_path: str | Path | None = None,
    params: DetectParams | None = None,
) -> SignalSet:
    params = params or DetectParams()
    proxy_path = Path(proxy_path)
    info = probe(proxy_path)
    duration = duration or info.duration
    kw: dict[str, np.ndarray] = {}
    if info.has_audio:
        kw["rms_db"], kw["flux"] = _audio_features(proxy_path, params.hop_sec)
    if info.has_video:
        kw["motion"], kw["cuts"], kw["flash"] = _video_features(proxy_path, params.hop_sec)
    if chat_path:
        kw["chat_offsets"] = load_chat_offsets(chat_path)
    return build_signals(duration, params, **kw)


# ------------------------------------------------------------------------------------------
# Peak picking
# ------------------------------------------------------------------------------------------
def combined_score(sig: SignalSet, params: DetectParams) -> np.ndarray:
    n = sig.n
    total = np.zeros(n)
    wsum = 0.0
    for name, arr in sig.norm.items():
        w = params.weights.get(name, 0.0)
        total += w * _fit(arr, n)
        wsum += w
    if wsum <= 0:
        return total
    return rolling_mean(total / wsum, max(1, int(params.smooth_sec / sig.hop_sec)))


def _reason(sig: SignalSet, lo: int, hi: int, scores: dict[str, float]) -> str:
    parts: list[tuple[float, str]] = []
    for name, val in scores.items():
        if val < 0.5:
            continue
        seg = sig.raw.get(name)
        if name == "loudness" and seg is not None:
            parts.append((val, f"loud spike (+{float(seg[lo:hi].max()):.0f} dB)"))
        elif name == "chat" and seg is not None:
            parts.append((val, f"chat surge ({float(seg[lo:hi].max()):.1f} msg/s)"))
        else:
            label = {
                "transients": "sharp transients",
                "motion": "motion burst",
                "cuts": "scene cuts",
                "flash": "flash / luminance jump",
            }[name]
            parts.append((val, label))
    parts.sort(reverse=True)
    return "; ".join(p for _, p in parts) or "sustained activity"


def pick_candidates(sig: SignalSet, params: DetectParams) -> list[DetectedCandidate]:
    hop, duration = sig.hop_sec, sig.duration
    score = combined_score(sig, params)
    n = len(score)
    if n == 0 or duration <= 0:
        return []
    min_len = min(params.min_len, duration)
    max_len = max(min_len, min(params.max_len, duration))
    available = np.ones(n, dtype=bool)
    picked: list[tuple[float, float, float, int]] = []  # start, end, peak score, peak idx

    for _ in range(n):
        if len(picked) >= params.top_k:
            break
        masked = np.where(available, score, -np.inf)
        idx = int(np.argmax(masked))
        peak = masked[idx]
        if not np.isfinite(peak) or peak <= 1e-6:
            break
        thr = params.expand_threshold * peak
        lo = hi = idx
        while lo > 0 and score[lo - 1] >= thr and (hi - lo + 2) * hop <= max_len * 0.7:
            lo -= 1
        while hi < n - 1 and score[hi + 1] >= thr and (hi - lo + 2) * hop <= max_len:
            hi += 1
        start, end = lo * hop, min(duration, (hi + 1) * hop)
        if end - start < min_len:  # grow, biased toward the build-up before the peak
            need = min_len - (end - start)
            start, end = start - need * 0.65, end + need * 0.35
        # Pre-roll: peaks are usually the *reaction*; keep the lead-up that explains it.
        start -= params.pre_roll_sec
        if end - start > max_len:
            end = max(start + max_len, min(end, idx * hop + 4.0))
            start = max(start, end - max_len)
        # Respect min_gap against already picked windows by pushing away from neighbours.
        for ps, pe, _, _ in picked:
            if start < pe + params.min_gap and end > ps - params.min_gap:
                peak_t = idx * hop
                if peak_t >= (ps + pe) / 2:
                    start = max(start, pe + params.min_gap)
                else:
                    end = min(end, ps - params.min_gap)
        if start < 0:
            end, start = min(duration, end - start), 0.0
        if end > duration:
            start, end = max(0.0, start - (end - duration)), duration
        valid = (
            end - start >= min_len * 0.6
            and start <= idx * hop <= end
            and all(
                end <= ps - params.min_gap or start >= pe + params.min_gap
                for ps, pe, _, _ in picked
            )
        )
        if valid:
            picked.append((start, end, float(peak), idx))
        # Block the window (+gap) — or just the peak neighbourhood if rejected.
        bl = int(max(0, (start - params.min_gap) / hop)) if valid else max(0, idx - 2)
        bh = int(min(n, np.ceil((end + params.min_gap) / hop))) if valid else min(n, idx + 3)
        available[bl:bh] = False

    out: list[DetectedCandidate] = []
    for rank, (start, end, peak, idx) in enumerate(sorted(picked, key=lambda p: -p[2]), 1):
        lo, hi = int(start / hop), max(int(start / hop) + 1, int(np.ceil(end / hop)))
        scores = {
            name: round(float(_fit(arr, n)[lo:hi].max()), 3) for name, arr in sig.norm.items()
        }
        out.append(
            DetectedCandidate(
                rank=rank,
                vod_start_sec=round(start, 3),
                vod_end_sec=round(end, 3),
                slice_start_sec=round(max(0.0, start - params.slice_pad_before_sec), 3),
                slice_end_sec=round(min(duration, end + params.slice_pad_after_sec), 3),
                vod_peak_sec=round(idx * hop, 3),
                score=round(min(1.0, peak), 4),
                reason=_reason(sig, lo, hi, scores),
                signal_scores=scores,
            )
        )
    return out


def detect(
    proxy_path: str | Path,
    duration: float | None = None,
    chat_path: str | Path | None = None,
    params: DetectParams | None = None,
) -> list[DetectedCandidate]:
    """Full Stage 1: proxy (+ optional chat) → ranked, padded candidate ranges."""
    params = params or DetectParams()
    sig = compute_signals(proxy_path, duration, chat_path, params)
    return pick_candidates(sig, params)
