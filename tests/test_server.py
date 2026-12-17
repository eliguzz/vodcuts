import json
import shutil
import time
from pathlib import Path

import httpx

from conftest import FakeLLM, FakeWhisper, running_server, seed_job, wait_for
from vodcut.agent.auto_curator import AutoCurator
from vodcut.config import Settings
from vodcut.media import captions
from vodcut.models import AutoCurateRequest, CandidateStatus, JobStatus, RenderStatus
from vodcut.server.db import Repository
from vodcut.server.storage import Storage


def test_restart_picks_up_where_it_left_off(tmp_path, monkeypatch):
    font = tmp_path / "custom.ttf"
    shutil.copy(captions.resolve_font_path(), font)
    settings = Settings(data_dir=tmp_path / "data", font_path=font, max_upload_mb=1)
    settings.data_dir.mkdir()
    repo, storage = Repository(settings.db_path), Storage(settings.jobs_dir)

    # died while transcribing one slice and rendering another
    busy = seed_job(repo, storage)
    repo.update_candidate(busy, "c02", status=CandidateStatus.TRANSCRIBING, words=None)
    repo.update_job(busy, status=JobStatus.TRANSCRIBING)
    render = repo.create_render(busy, "c01", 0.5, 4, "half done", {})["id"]
    repo.update_render(render, status=RenderStatus.RENDERING)
    # died right after the last transcript, before the job was marked ready
    waiting = seed_job(repo, storage, clips=1)
    repo.update_job(
        waiting,
        status=JobStatus.TRANSCRIBING,
        curate_status="pending",
        auto_curate=AutoCurateRequest(clips=1).model_dump(),
    )
    # older than the 72h limit
    old = seed_job(repo, storage, clips=1)
    repo._exec("UPDATE jobs SET created_at = ? WHERE id = ?", (time.time() - 73 * 3600, old))
    repo.close()

    fonts = []
    load_font = captions._load_font
    monkeypatch.setattr(captions, "_load_font", lambda p, s: fonts.append(p) or load_font(p, s))
    pick = {"candidate_id": "c01", "start_sec": 0, "end_sec": 7, "title": "Saved"}
    llm = FakeLLM(json.dumps({"clips": [pick]}))

    with running_server(
        settings,
        transcriber=FakeWhisper(),
        curator_factory=lambda: AutoCurator(settings, client=llm),
    ) as (url, service):
        db = service.repo
        wait_for(lambda: db.get_render(render)["status"] == "done")
        wait_for(lambda: db.get_job(busy)["status"] == "ready")
        wait_for(lambda: db.get_job(waiting)["curate_status"] == "done")
        wait_for(lambda: [r["status"] for r in db.list_renders(waiting)] == ["done"])
        wait_for(lambda: db.get_job(old)["status"] == "expired")
        assert not (settings.jobs_dir / old).exists()
        assert set(fonts) == {str(font)}

        # over the 1 MB limit: one obvious from the headers, one only once it is being saved
        good_slice = Path(db.get_candidate(busy, "c01")["slice_path"])
        size_before = good_slice.stat().st_size
        slice_url = f"{url}/api/jobs/{busy}/candidates/c01/slice"
        for size in (3_000_000, 1_500_000):
            big = httpx.post(slice_url, files={"file": ("big.mp4", b"x" * size)})
            assert big.status_code == 413
        assert not list(settings.jobs_dir.rglob("*.part"))
        assert good_slice.stat().st_size == size_before
