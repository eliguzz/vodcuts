import subprocess

import numpy as np
import pytest

from vodcut.media.ffmpeg import extract_wav, probe
from vodcut.media.render import render_clip
from vodcut.media.voice_fx import TimeMap, read_wav
from vodcut.models import RenderConfig, VoiceFxConfig, WordTimestamp

BEEPS = [1, 3, 5, 7]


def first_of_each(on, rate):
    """Start time of every burst, ignoring gaps shorter than 0.3s."""
    idx = np.where(on)[0]
    return idx[np.diff(idx, prepend=-rate) > rate * 0.3] / rate


def test_audio_video_and_captions_stay_synced(tmp_path):
    # black video that beeps and flashes white at the same moment
    src = tmp_path / "beeps.mkv"
    beeps = "+".join(f"between(t,{b},{b + 0.04})*0.8*sin(2*PI*1000*t)" for b in BEEPS)
    flashes = ",".join(f"drawbox=c=white:t=fill:enable='between(t,{b},{b + 0.1})'" for b in BEEPS)
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-loglevel", "error",
         "-f", "lavfi", "-i", "color=c=black:s=360x640:r=60:d=8",
         "-f", "lavfi", "-i", f"aevalsrc='{beeps}':s=48000:d=8",
         "-vf", f"{flashes},format=yuv420p", "-c:v", "libx264", "-preset", "ultrafast",
         "-c:a", "pcm_s16le", str(src)],
        check=True,
    )  # fmt: skip
    words = [
        WordTimestamp(word=w, start=s, end=e)
        for w, s, e in [("ok", 1.3, 1.6), ("then.", 1.7, 2.2), ("go", 3.6, 3.9), ("now.", 4, 4.5),
                        ("last", 5.6, 5.9), ("one.", 6, 6.4)]
    ]  # fmt: skip

    # 1.0 only changes the pitch, 1.25 also speeds up the end of each sentence
    for speed in (1.0, 1.25):
        fx = VoiceFxConfig(enabled=True, edge_words=1, speed_factor=speed, pitch_semitones=-3)
        out = render_clip(src, tmp_path / "out.mp4", words, 0, 8, RenderConfig(voice_fx=fx))
        assert len(out.fx_windows) == 3
        time = TimeMap.from_windows(out.fx_windows, 8, speed)
        assert (time.duration < 7.9) == (speed > 1)
        assert probe(out.out_path).duration == pytest.approx(time.duration, abs=0.05)

        audio, rate = read_wav(extract_wav(out.out_path, tmp_path / "a.wav"))
        heard = first_of_each(abs(audio[:, 0]) > 0.2, rate)
        raw = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", str(out.out_path),
             "-vf", "scale=18:32,format=gray", "-f", "rawvideo", "pipe:1"],
            check=True, capture_output=True,
        ).stdout  # fmt: skip
        frames = np.frombuffer(raw, np.uint8).reshape(-1, 32, 18)
        seen = first_of_each(frames[:, :10].mean(axis=(1, 2)) > 128, 60)  # above the captions

        expected = [time.map(b) for b in BEEPS]
        assert heard == pytest.approx(expected, abs=0.05)
        assert seen == pytest.approx(expected, abs=0.05)
        assert [w.start for w in out.caption_words] == pytest.approx(
            [time.map(w.start) for w in words]
        )
