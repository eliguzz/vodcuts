import json

import numpy as np
import pytest
from typer.testing import CliRunner

from conftest import FakeLLM, FakeWhisper, make_video, running_server
from vodcut.agent.auto_curator import AutoCurator
from vodcut.client.cli import app
from vodcut.config import Settings
from vodcut.media.ffmpeg import probe, run


def grab_frame(path, t):
    # rgb frame scaled down to 90x160
    raw = run(["ffmpeg", "-loglevel", "error", "-ss", str(t), "-i", str(path), "-frames:v", "1",
               "-vf", "scale=90:160", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(160, 90, 3).astype(int)


def test_one_command_turns_a_vod_into_captioned_clips(tmp_path):
    vod = make_video(tmp_path / "vod.mp4", 90, hype=(40, 46), fps=60)
    pick = {"candidate_id": "c01", "start_sec": 2, "end_sec": 14, "title": "Insane clutch!"}
    llm, whisper = FakeLLM(json.dumps({"clips": [pick]})), FakeWhisper()
    settings = Settings(data_dir=tmp_path / "data", api_key="key")

    with running_server(
        settings,
        transcriber=whisper,
        curator_factory=lambda: AutoCurator(settings, client=llm),
    ) as (url, service):
        result = CliRunner().invoke(
            app,
            ["submit", str(vod), "--server", url, "--api-key", "key", "--top", "2", "--auto",
             "--clips", "1", "--vocab", "Jett", "--wait", "--out", str(tmp_path / "clips")],
        )  # fmt: skip
        assert result.exit_code == 0, result.output
        job_id = service.list_jobs(1)["jobs"][0]["job_id"]
        top = service.job_state(job_id)["candidates"][0]

    # found the hype moment, and kept the lead-up before it
    assert 39 <= top["vod_peak_sec"] <= 47
    assert top["vod_start_sec"] <= top["vod_peak_sec"] - 8
    assert top["slice_start_sec"] < top["vod_start_sec"]
    assert whisper.prompts[0] == "Jett"
    assert "peak" in llm.prompts[0]

    (clip,) = (tmp_path / "clips").glob("*.mp4")
    info = probe(clip)
    assert (info.width, info.height, info.fps) == (360, 640, 60)
    assert (info.video_codec, info.audio_codec) == ("h264", "aac")
    assert info.duration == pytest.approx(12, abs=0.6)  # cuts snap to whole words

    # the purple pill is really in the video, up in the caption band
    band = grab_frame(clip, 3)[57:70]
    purple = (abs(band - [0x9B, 0x2F, 0xC9]) < 45).all(axis=-1)
    assert purple.sum() > 10
