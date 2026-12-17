import os
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import uvicorn

from vodcut.media.ffmpeg import probe
from vodcut.models import CandidateStatus, DetectedCandidate, JobCreate, JobStatus, WordTimestamp
from vodcut.server.app import create_app


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    # don't let a real API key or .env leak into the tests
    for name in list(os.environ):
        if name.startswith(("VODCUT_", "OPENAI_")):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


def make_video(path, duration, hype=None, fps=30):
    """Quiet vertical video. hype=(start, end) makes that part loud and flashes the screen."""
    audio = "0.05*sin(2*PI*180*t)*gt(sin(2*PI*3*t),0)+0.01*(random(0)-0.5)"
    video = "format=yuv420p"
    if hype:
        a, b = hype
        audio += f"+between(t,{a},{b})*0.8*sin(2*PI*620*t)"
        video = f"drawbox=c=white:t=fill:enable='between(t,{a},{a + 0.75})'," + video
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-loglevel", "error",
         "-f", "lavfi", "-i", f"testsrc2=s=360x640:r={fps}:d={duration}",
         "-f", "lavfi", "-i", f"aevalsrc='{audio}':s=48000:d={duration}",
         "-vf", video, "-c:v", "libx264", "-preset", "ultrafast", "-g", str(fps * 2),
         "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )  # fmt: skip
    return path


def talk(duration):
    """Fake transcript: the same sentence over and over until the time runs out."""
    words, t = [], 0.3
    while True:
        for w in ["bro", "I", "literally", "clutched", "the", "entire", "round!"]:
            if t + 0.3 > duration:
                return words
            words.append(WordTimestamp(word=w, start=round(t, 2), end=round(t + 0.3, 2)))
            t += 0.4
        t += 0.6


class FakeWhisper:
    def __init__(self):
        self.prompts = []

    def transcribe(self, media_path, initial_prompt=None):
        self.prompts.append(initial_prompt)
        return talk(probe(media_path).duration)


class FakeLLM:
    """Looks like openai.OpenAI(). Plays back replies and keeps the prompts it was sent."""

    def __init__(self, *replies, no_json_schema=False):
        self.replies = list(replies)
        self.no_json_schema = no_json_schema
        self.prompts = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, messages, response_format=None, **_):
        if self.no_json_schema and (response_format or {}).get("type") == "json_schema":
            err = RuntimeError("json_schema not supported")
            err.status_code = 400
            raise err
        self.prompts.append(messages[-1]["content"])
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10),
        )


@contextmanager
def running_server(settings, **kwargs):
    """The real app on a real port, so the CLI can talk to it like normal."""
    app = create_app(settings, **kwargs)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        wait_for(lambda: server.started)
        yield f"http://127.0.0.1:{sock.getsockname()[1]}", app.state.service
    finally:
        server.should_exit = True
        thread.join(15)
        sock.close()


def seed_job(repo, storage, clips=2):
    """A finished job with 8s slices. Each reaction is 5s into its slice."""
    job_id = repo.create_job(
        JobCreate(source_name="vod.mkv", duration_sec=7200, width=360, height=640, fps=30)
    )["id"]
    repo.replace_candidates(
        job_id,
        [
            DetectedCandidate(
                rank=i, score=1 - i / 10, reason="loud spike", signal_scores={},
                slice_start_sec=1000 * i, slice_end_sec=1000 * i + 8,
                vod_start_sec=1000 * i + 1, vod_end_sec=1000 * i + 7, vod_peak_sec=1000 * i + 5,
            )
            for i in range(1, clips + 1)
        ],
    )  # fmt: skip
    for i in range(1, clips + 1):
        path = make_video(storage.slice_path(job_id, f"c{i:02d}"), 8)
        repo.update_candidate(
            job_id,
            f"c{i:02d}",
            slice_path=str(path),
            slice_duration_sec=8.0,
            words=[w.model_dump() for w in talk(8)],
            status=CandidateStatus.TRANSCRIBED,
        )
    repo.update_job(job_id, status=JobStatus.READY)
    return job_id


def wait_for(check, timeout=60):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if result := check():
            return result
        time.sleep(0.05)
    raise AssertionError("timed out waiting")
