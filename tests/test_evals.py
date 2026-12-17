import json

import pytest
from typer.testing import CliRunner

from conftest import FakeLLM, FakeWhisper, make_video, running_server
from vodcut.agent.auto_curator import AutoCurator, briefs_from_api
from vodcut.client.cli import app
from vodcut.config import Settings
from vodcut.evals.runner import run_eval
from vodcut.server.service import build_briefs


def test_exported_job_scores_the_same_moment_the_server_found(tmp_path):
    vod = make_video(tmp_path / "vod.mp4", 80, hype=(40, 46))
    settings = Settings(data_dir=tmp_path / "data")
    exported = tmp_path / "candidates.json"

    with running_server(settings, transcriber=FakeWhisper()) as (url, service):
        cli = CliRunner()
        result = cli.invoke(app, ["submit", str(vod), "-s", url, "--top", "1", "--wait"])
        assert result.exit_code == 0, result.output
        assert "Transcripts are ready" in result.output  # no --auto, so nothing to download
        job_id = service.list_jobs(1)["jobs"][0]["job_id"]

        result = cli.invoke(app, ["eval-export", job_id, "--out", str(exported), "-s", url])
        assert result.exit_code == 0, result.output
        # the standalone curator has to see exactly what the server's own curator sees
        job = service.job_state(job_id)
        words = {"c01": service.candidate_words(job_id, "c01")}
        (server_brief,) = build_briefs(service.repo, job_id)
        assert briefs_from_api(job, words) == [server_brief]

    dataset = tmp_path / "dataset.json"
    real_clips = [
        {"start_sec": 35, "end_sec": 50, "views": 900},
        {"start_sec": 2000, "end_sec": 2020, "views": 5},
    ]
    dataset.write_text(json.dumps({"vods": [
        {"name": "test", "candidates_path": exported.name, "ground_truth_clips": real_clips}
    ]}))  # fmt: skip

    # local models are messy: no json_schema support, then chatter, then json in a code block
    peak = server_brief.peak_sec
    pick = {"candidate_id": "c01", "start_sec": peak - 8, "end_sec": peak + 6, "title": "Clutch"}
    llm = FakeLLM(
        "c01 looks great!",
        f"<think>hmm</think>\n```json\n{json.dumps({'clips': [pick]})}\n```",
        no_json_schema=True,
    )
    curator = AutoCurator(settings, client=llm)
    score = run_eval(dataset, k=1, use_llm=True, curator=curator, top_gt=1)["summary"]

    assert f"peak {peak:.1f}s" in llm.prompts[0]
    assert len(llm.prompts) == 2
    assert score["stage2"]["precision"] == 1
    assert score["stage2"]["recall"] == pytest.approx(0.5)  # nobody could find the 5 view one
    assert score["stage2"]["hit_rate"] == 1
