"""Eval dataset schema & loader.

Example ``dataset.json`` (paths are relative to the dataset file)::

    {
      "name": "my-streams",
      "vods": [
        {
          "name": "2026-12-01 ranked grind",
          "proxy_path": "proxies/2026-12-01.mkv",
          "chat_path": "chat/2026-12-01.json",
          "candidates_path": "candidates/2026-12-01.json",
          "ground_truth_clips": [
            {"start_sec": 4462.0, "end_sec": 4490.0, "views": 1830},
            {"start_sec": 9120.5, "end_sec": 9151.0, "views": 640}
          ]
        }
      ]
    }

* ``proxy_path`` (or ``video_path``, proxied on the fly) feeds Stage 1 DSP detection.
* ``candidates_path`` holds candidates *with transcripts* for Stage 2 (LLM reranking). Export
  one from a finished server job with ``vodcut eval-export <job_id> --out file.json``.
* ``ground_truth_clips`` are e.g. real Twitch viewer clips (offsets in VOD seconds + views).
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from vodcut.models import WordTimestamp


class GroundTruthClip(BaseModel):
    start_sec: float
    end_sec: float
    views: int = 0

    @model_validator(mode="after")
    def _order(self) -> GroundTruthClip:
        if self.end_sec <= self.start_sec:
            raise ValueError("ground-truth end_sec must be > start_sec")
        return self


class EvalCandidate(BaseModel):
    candidate_id: str
    rank: int
    score: float
    reason: str = ""
    vod_start_sec: float
    vod_end_sec: float
    vod_peak_sec: float | None = None
    slice_start_sec: float
    slice_duration_sec: float
    words: list[WordTimestamp] = Field(default_factory=list)


class EvalVod(BaseModel):
    name: str
    proxy_path: Path | None = None
    video_path: Path | None = None
    chat_path: Path | None = None
    candidates_path: Path | None = None
    duration_sec: float | None = None
    ground_truth_clips: list[GroundTruthClip]

    def load_candidates(self) -> list[EvalCandidate]:
        if not self.candidates_path:
            return []
        data = json.loads(Path(self.candidates_path).read_text(encoding="utf-8"))
        items = data.get("candidates", data) if isinstance(data, dict) else data
        return [EvalCandidate.model_validate(c) for c in items]


class EvalDataset(BaseModel):
    name: str = "vodcut-eval"
    vods: list[EvalVod]


def load_dataset(path: str | Path) -> EvalDataset:
    path = Path(path)
    ds = EvalDataset.model_validate_json(path.read_text(encoding="utf-8"))
    base = path.parent
    for v in ds.vods:
        for attr in ("proxy_path", "video_path", "chat_path", "candidates_path"):
            p = getattr(v, attr)
            if p is not None and not p.is_absolute():
                setattr(v, attr, (base / p).resolve())
    return ds
