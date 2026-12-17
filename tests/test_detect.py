import numpy as np

from vodcut.media import detect
from vodcut.media.detect import DetectParams, build_signals, pick_candidates


def test_finds_yells_in_quiet_and_loud_parts_of_a_stream(tmp_path, monkeypatch):
    # 2 hours at 2 samples/sec. The second hour is way louder, with one yell in each hour.
    # The loud hour itself is not a highlight, only the yells are.
    noise = np.random.default_rng(0).normal(0, 0.5, 14400)
    loudness = np.where(np.arange(14400) < 7200, -40.0, -15.0) + noise
    for yell in (1800, 5400):
        loudness[yell * 2 : yell * 2 + 6] += 14

    params = DetectParams(top_k=2)
    found = pick_candidates(build_signals(7200, params, rms_db=loudness), params)
    found.sort(key=lambda c: c.vod_peak_sec)

    assert len(found) == 2
    for clip, yell in zip(found, (1800, 5400), strict=True):
        assert abs(clip.vod_peak_sec - yell) < 4
        assert "loud spike" in clip.reason
        # starts before the yell, not on it, and the slice has even more room
        assert clip.vod_start_sec <= yell - 8
        assert clip.vod_start_sec - clip.slice_start_sec == params.slice_pad_before_sec
        assert clip.slice_end_sec - clip.vod_end_sec == params.slice_pad_after_sec
        assert clip.vod_end_sec - clip.vod_start_sec <= params.max_len

    # proxy that got cut off in the middle of a frame: use the full frames, don't crash
    frame = 64 * 36
    fake_ffmpeg = tmp_path / "ffmpeg"
    fake_ffmpeg.write_text(f"#!/bin/sh\nhead -c {frame * 240 + 1000} /dev/zero\n")
    fake_ffmpeg.chmod(0o755)
    monkeypatch.setattr(detect, "ffmpeg_bin", lambda: str(fake_ffmpeg))
    motion, _, _ = detect._video_features(tmp_path / "proxy.mkv", hop_sec=0.5)
    assert len(motion) == 120
