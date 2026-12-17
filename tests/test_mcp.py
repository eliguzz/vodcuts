import json

import httpx
from mcp import Client

from conftest import FakeWhisper, running_server, seed_job, wait_for
from vodcut.config import Settings
from vodcut.server.mcp_server import TOOL_NAMES, HttpBackend, build_mcp


async def test_agent_can_make_clips_and_gets_useful_errors(tmp_path):
    settings = Settings(data_dir=tmp_path / "data", api_key="key")
    with running_server(settings, transcriber=FakeWhisper()) as (url, service):
        job = seed_job(service.repo, service.storage)
        assert httpx.post(f"{url}/mcp", json={}).status_code == 401
        assert httpx.get(f"{url}/api/jobs").status_code == 401
        assert httpx.get(f"{url}/health").status_code == 200

        async with Client(build_mcp(HttpBackend(url, "key"))) as agent:

            async def call(tool, **args):
                return json.loads((await agent.call_tool(tool, args)).content[0].text)

            assert tuple(t.name for t in (await agent.list_tools()).tools) == TOOL_NAMES
            assert (await call("list_jobs"))["jobs"][0]["job_id"] == job
            found = (await call("list_candidates", job_id=job, min_score=0.85))["candidates"]
            assert [c["candidate_id"] for c in found] == ["c01"]
            assert found[0]["vod_timestamp_str"] == "00:16:41"

            words = await call("get_candidate_words", job_id=job, candidate_id="c01")
            assert words["peak_sec"] == 5  # inside the slice, not the whole vod
            start, end = words["suggested_range"]
            assert 0 <= start < words["peak_sec"] < end <= 8

            clip = await call("render_clip", job_id=job, candidate_id="c01", start_sec=start,
                              end_sec=end, title="Good one")  # fmt: skip
            assert clip["status"] == "queued"

            # the classic agent mistake is using vod time. one bad clip can't sink the batch
            batch = await call("render_batch", job_id=job, clips=[
                {"candidate_id": "c02", "voice_fx": True, "pill_color": "green"},
                {"candidate_id": "c01", "start_sec": 1001, "end_sec": 1007},
            ])  # fmt: skip
            good, bad = batch["renders"]
            assert good["status"] == "queued"
            assert "slice-relative" in bad["error"]
            assert "list_jobs" in (await call("get_job_status", job_id="nope"))["error"]

        def finished():
            renders = service.job_state(job)["renders"]
            return all(r["status"] in ("done", "failed") for r in renders) and renders

        renders = {r["candidate_id"]: r for r in wait_for(finished)}
        assert {r["status"] for r in renders.values()} == {"done"}
        assert renders["c01"]["pill_color"] == "purple"
        assert renders["c02"]["pill_color"] == "green" and renders["c02"]["voice_fx"]
