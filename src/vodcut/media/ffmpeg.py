"""Safe FFmpeg/FFprobe subprocess wrappers (argument lists only, never ``shell=True``)."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


class FFmpegError(RuntimeError):
    """Raised when an ffmpeg/ffprobe invocation fails; carries the tail of stderr."""


def ffmpeg_bin() -> str:
    return os.environ.get("VODCUT_FFMPEG", "ffmpeg")


def ffprobe_bin() -> str:
    return os.environ.get("VODCUT_FFPROBE", "ffprobe")


def check_binaries() -> None:
    for b in (ffmpeg_bin(), ffprobe_bin()):
        if shutil.which(b) is None:
            raise FFmpegError(
                f"'{b}' not found on PATH. Install ffmpeg (Fedora: `sudo dnf install ffmpeg-free` "
                "or RPM Fusion `ffmpeg`; Ubuntu: `sudo apt install ffmpeg`)."
            )


def run(cmd: Sequence[str], timeout: float | None = None) -> subprocess.CompletedProcess[bytes]:
    proc = subprocess.run(list(cmd), capture_output=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        tail = proc.stderr.decode(errors="replace")[-2000:]
        raise FFmpegError(f"{Path(cmd[0]).name} failed ({proc.returncode}): {tail}")
    return proc


# ------------------------------------------------------------------------------------------
# Capability detection
# ------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def available_encoders() -> frozenset[str]:
    out = run([ffmpeg_bin(), "-hide_banner", "-encoders"]).stdout.decode(errors="replace")
    names = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[0][0] in "VAS":
            names.add(parts[1])
    return frozenset(names)


@lru_cache(maxsize=1)
def available_filters() -> frozenset[str]:
    out = run([ffmpeg_bin(), "-hide_banner", "-filters"]).stdout.decode(errors="replace")
    names = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and "->" in parts[2]:
            names.add(parts[1])
    return frozenset(names)


def has_filter(name: str) -> bool:
    return name in available_filters()


def pick_video_encoder(prefer: Iterable[str] = ("libx264", "libopenh264", "mpeg4")) -> str:
    """libx264 → libopenh264 (stock Fedora ffmpeg-free) → mpeg4."""
    enc = available_encoders()
    for name in prefer:
        if name in enc:
            return name
    raise FFmpegError("No usable video encoder (libx264/libopenh264/mpeg4) found in ffmpeg.")


def video_encoder_args(
    encoder: str, quality: str = "proxy", crf: int = 20, preset: str = ""
) -> list[str]:
    if encoder == "libx264":
        if quality == "proxy":
            return ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "28"]
        return ["-c:v", "libx264", "-preset", preset or "veryfast", "-crf", str(crf)]
    if encoder == "libopenh264":
        rate = "48k" if quality == "proxy" else "8M"
        return ["-c:v", "libopenh264", "-b:v", rate]
    if encoder == "mpeg4":
        return ["-c:v", "mpeg4", "-q:v", "8" if quality == "proxy" else "3"]
    raise FFmpegError(f"Unsupported encoder {encoder}")


def pick_proxy_audio_args() -> list[str]:
    enc = available_encoders()
    if "libopus" in enc:
        return ["-c:a", "libopus", "-b:a", "24k"]
    if "aac" in enc:
        return ["-c:a", "aac", "-b:a", "32k"]
    return ["-c:a", "pcm_s16le"]


# ------------------------------------------------------------------------------------------
# Probe
# ------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MediaInfo:
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    has_video: bool
    video_codec: str | None
    audio_codec: str | None
    start_time: float
    audio_sample_rate: int | None = None


def _parse_rate(r: str | None) -> float:
    if not r or r in ("0/0", "N/A"):
        return 0.0
    if "/" in r:
        n, d = r.split("/")
        return float(n) / float(d) if float(d) else 0.0
    return float(r)


def probe(path: str | Path) -> MediaInfo:
    out = run(
        [
            ffprobe_bin(),
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
    ).stdout
    data = json.loads(out)
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = data.get("format", {})
    duration = float(fmt.get("duration") or (v or {}).get("duration") or 0.0)
    fps = 0.0
    if v:
        fps = _parse_rate(v.get("avg_frame_rate")) or _parse_rate(v.get("r_frame_rate"))
    width, height = (int(v.get("width", 0)), int(v.get("height", 0))) if v else (0, 0)
    if v:  # honour rotation metadata (phones / some capture tools)
        rot = 0
        for sd in v.get("side_data_list", []) or []:
            if "rotation" in sd:
                rot = int(sd["rotation"])
        rot = rot or int((v.get("tags") or {}).get("rotate", 0) or 0)
        if abs(rot) % 180 == 90:
            width, height = height, width
    return MediaInfo(
        duration=duration,
        width=width,
        height=height,
        fps=round(fps, 3),
        has_audio=a is not None,
        has_video=v is not None,
        video_codec=v.get("codec_name") if v else None,
        audio_codec=a.get("codec_name") if a else None,
        start_time=float(fmt.get("start_time") or 0.0),
        audio_sample_rate=int(a["sample_rate"]) if a and a.get("sample_rate") else None,
    )


# ------------------------------------------------------------------------------------------
# Progress-aware runner
# ------------------------------------------------------------------------------------------
def run_with_progress(
    cmd: Sequence[str],
    total_sec: float,
    on_progress: Callable[[float], None] | None = None,
) -> None:
    """Run ffmpeg with ``-progress pipe:1`` and report processed seconds."""
    full = [cmd[0], "-progress", "pipe:1", "-nostats", *cmd[1:]]
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(full, stdout=subprocess.PIPE, stderr=err)
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.decode(errors="replace").strip()
            if line.startswith("out_time_us=") and on_progress:
                try:
                    us = int(line.split("=", 1)[1])
                except ValueError:
                    continue
                on_progress(min(total_sec, max(0.0, us / 1e6)))
        rc = proc.wait()
        if rc != 0:
            err.seek(0)
            raise FFmpegError(
                f"ffmpeg failed ({rc}): {err.read().decode(errors='replace')[-2000:]}"
            )
    if on_progress:
        on_progress(total_sec)


# ------------------------------------------------------------------------------------------
# Phase 1: analysis proxy (client side)
# ------------------------------------------------------------------------------------------
PROXY_W, PROXY_H, PROXY_FPS, PROXY_SR = 64, 36, 4, 16000


def build_proxy_cmd(src: str | Path, dst: str | Path, encoder: str | None = None) -> list[str]:
    encoder = encoder or pick_video_encoder()
    vf = f"fps={PROXY_FPS},scale={PROXY_W}:{PROXY_H}:flags=area,format=gray"
    if encoder != "libx264":  # openh264/mpeg4 want yuv420p input
        vf += ",format=yuv420p"
    return [
        ffmpeg_bin(), "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-map", "0:v:0", "-map", "0:a:0?",
        "-vf", vf, *video_encoder_args(encoder, "proxy"), "-g", str(PROXY_FPS * 10),
        "-ac", "1", "-ar", str(PROXY_SR), *pick_proxy_audio_args(),
        "-f", "matroska", str(dst),
    ]  # fmt: skip


def build_proxy(
    src: str | Path,
    dst: str | Path,
    on_progress: Callable[[float], None] | None = None,
    duration: float | None = None,
) -> Path:
    """Downsample a raw VOD to a ~10 MB/hour analysis proxy (16 kHz mono + 64×36 gray 4 fps)."""
    dst = Path(dst)
    total = duration if duration is not None else probe(src).duration
    run_with_progress(build_proxy_cmd(src, dst), total, on_progress)
    return dst


# ------------------------------------------------------------------------------------------
# Phase 2: lossless slicing (client side)
# ------------------------------------------------------------------------------------------
def keyframe_at_or_before(src: str | Path, t: float, lookback: float = 20.0) -> float | None:
    """Timestamp of the last video keyframe <= t (absolute, relative to stream start)."""
    lo = max(0.0, t - lookback)
    try:
        out = run(
            [
                ffprobe_bin(),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-skip_frame",
                "nokey",
                "-show_entries",
                "frame=pts_time,best_effort_timestamp_time",
                "-of",
                "csv=p=0",
                "-read_intervals",
                f"{lo:.3f}%{t + 0.5:.3f}",
                str(src),
            ]
        ).stdout.decode()
    except FFmpegError:
        return None
    times: list[float] = []
    for line in out.splitlines():
        for tok in line.split(","):
            tok = tok.strip()
            if tok and tok != "N/A":
                try:
                    times.append(float(tok))
                    break
                except ValueError:
                    continue
    best = [x for x in times if x <= t + 1e-3]
    return max(best) if best else None


@dataclass(frozen=True)
class SliceInfo:
    path: Path
    requested_start: float
    actual_start: float
    duration: float


def lossless_slice(src: str | Path, start: float, end: float, dst: str | Path) -> SliceInfo:
    """Stream-copy ``[start, end]``. ``actual_start`` is the keyframe the copy snapped to."""
    dst = Path(dst)
    run(
        [
            ffmpeg_bin(),
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start:.3f}",
            "-to",
            f"{end:.3f}",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            "-movflags",
            "+faststart",
            str(dst),
        ]
    )
    src_start = 0.0
    with contextlib.suppress(FFmpegError):
        src_start = probe(src).start_time
    kf = keyframe_at_or_before(src, start + src_start)
    actual = (kf - src_start) if kf is not None else start
    actual = max(0.0, min(start, actual))
    info = probe(dst)
    return SliceInfo(
        path=dst, requested_start=start, actual_start=round(actual, 3), duration=info.duration
    )


# ------------------------------------------------------------------------------------------
# Audio helpers (server side)
# ------------------------------------------------------------------------------------------
def extract_wav(
    src: str | Path,
    dst: str | Path,
    start: float = 0.0,
    duration: float | None = None,
    sample_rate: int = 48000,
    channels: int = 2,
) -> Path:
    cmd = [ffmpeg_bin(), "-nostdin", "-y", "-hide_banner", "-loglevel", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.6f}"]
    if duration is not None:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += [
        "-i", str(src), "-vn", "-ac", str(channels), "-ar", str(sample_rate),
        "-c:a", "pcm_s16le", str(dst),
    ]  # fmt: skip
    run(cmd)
    return Path(dst)


def pitch_shift_wav(src: str | Path, dst: str | Path, semitones: float, sample_rate: int) -> Path:
    """Time-preserving pitch shift of a whole WAV (rubberband, or asetrate+atempo fallback)."""
    ratio = 2 ** (semitones / 12.0)
    if has_filter("rubberband"):
        af = f"rubberband=pitch={ratio:.6f}:pitchq=quality:transients=smooth"
    else:
        af = f"asetrate={sample_rate * ratio:.3f},aresample={sample_rate},atempo={1 / ratio:.6f}"
    run(
        [
            ffmpeg_bin(),
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-af",
            af,
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
    )
    return Path(dst)


def tempo_pitch_filter(speed: float, semitones: float, sample_rate: int) -> str:
    """Audio filter for a time-scaled (sped-up) and optionally pitch-shifted segment."""
    ratio = 2 ** (semitones / 12.0)
    if has_filter("rubberband"):
        return f"rubberband=tempo={speed:.6f}:pitch={ratio:.6f}:pitchq=quality"
    chain = [f"asetrate={sample_rate * ratio:.3f}", f"aresample={sample_rate}"]
    remaining = speed / ratio
    while remaining > 2.0:
        chain.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        chain.append("atempo=0.5")
        remaining /= 0.5
    chain.append(f"atempo={remaining:.6f}")
    return ",".join(chain)


# ------------------------------------------------------------------------------------------
# Final composite: base video + piped RGBA caption strip
# ------------------------------------------------------------------------------------------
def mux_and_overlay(
    *,
    input_args: Sequence[str],
    filter_complex: str,
    maps: Sequence[str],
    out_path: str | Path,
    frames: Iterable[bytes],
    strip_size: tuple[int, int],
    overlay_fps: int,
    crf: int = 20,
    preset: str = "veryfast",
    out_fps: float | None = None,
) -> None:
    """Encode the final clip, feeding caption RGBA frames to ffmpeg's stdin.

    ``input_args`` describes every input *before* the caption pipe; the caption pipe is
    appended as the last input, so callers must reference it by that index.
    """
    w, h = strip_size
    encoder = pick_video_encoder()
    cmd = [ffmpeg_bin(), "-nostdin", "-y", "-hide_banner", "-loglevel", "error"]
    cmd += list(input_args)
    cmd += [
        "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-r", str(overlay_fps),
        "-i", "pipe:0",
        "-filter_complex", filter_complex,
    ]  # fmt: skip
    for m in maps:
        cmd += ["-map", m]
    cmd += video_encoder_args(encoder, "final", crf=crf, preset=preset)
    if out_fps:
        cmd += ["-r", f"{out_fps:g}"]
    cmd += [
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
        "-movflags", "+faststart", str(out_path),
    ]  # fmt: skip
    # stdin=PIPE is the caption feed; "-nostdin" only disables interactive keys.
    cmd.remove("-nostdin")
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err)
        assert proc.stdin is not None
        broken = False
        try:
            for frame in frames:
                proc.stdin.write(frame)
        except BrokenPipeError:
            broken = True
        finally:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                broken = True
        rc = proc.wait()
        if rc != 0:
            err.seek(0)
            msg = err.read().decode(errors="replace")[-2500:]
            raise FFmpegError(
                f"ffmpeg render failed ({rc}){' [broken pipe]' if broken else ''}: {msg}"
            )
