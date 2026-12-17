"""Eval runner: Stage 1 (DSP) vs Stage 1+2 (DSP + LLM rerank) against ground-truth clips.

Metrics (per VOD, then macro-averaged):

* ``precision@K`` – fraction of the top-K predictions matching any ground-truth clip.
* ``recall@K`` – fraction of ground-truth clips matched by any top-K prediction.
* ``hit_rate@K`` – fraction of the *top* ground-truth clips (by views, default top 10) that are
  matched by a top-K prediction.

A prediction matches a ground-truth clip when temporal IoU >= 0.25 **or** their midpoints are
within ±15 s (clips from viewers are often short, so IoU alone is too strict).
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vodcut.evals.dataset import EvalCandidate, EvalVod, GroundTruthClip, load_dataset

Interval = tuple[float, float]


def iou(a: Interval, b: Interval) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def is_match(pred: Interval, gt: Interval, iou_thr: float = 0.25, mid_tol: float = 15.0) -> bool:
    if iou(pred, gt) >= iou_thr:
        return True
    return abs((pred[0] + pred[1]) / 2 - (gt[0] + gt[1]) / 2) <= mid_tol


def score_predictions(
    preds: Sequence[Interval],
    gts: Sequence[GroundTruthClip],
    k: int,
    top_gt: int = 10,
    iou_thr: float = 0.25,
    mid_tol: float = 15.0,
) -> dict[str, float]:
    top = list(preds[:k])
    gt_iv = [(g.start_sec, g.end_sec) for g in gts]
    if not top or not gt_iv:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "hit_rate": 0.0,
            "n_pred": len(top),
            "n_gt": len(gt_iv),
        }
    pred_hits = sum(any(is_match(p, g, iou_thr, mid_tol) for g in gt_iv) for p in top)
    gt_hits = [any(is_match(p, g, iou_thr, mid_tol) for p in top) for g in gt_iv]
    ranked_gt = sorted(range(len(gts)), key=lambda i: -gts[i].views)[:top_gt]
    hit = sum(gt_hits[i] for i in ranked_gt) / len(ranked_gt)
    return {
        "precision": pred_hits / len(top),
        "recall": sum(gt_hits) / len(gt_iv),
        "hit_rate": hit,
        "n_pred": len(top),
        "n_gt": len(gt_iv),
    }


def _mean(rows: list[dict[str, float]], key: str) -> float:
    vals = [r[key] for r in rows if r is not None and key in r]
    return sum(vals) / len(vals) if vals else 0.0


def _stage1(vod: EvalVod, cands: list[EvalCandidate], k: int) -> tuple[list[Interval], float, str]:
    """Run DSP detection on the proxy (building one from video if needed)."""
    t0 = time.monotonic()
    if vod.proxy_path or vod.video_path:
        from vodcut.media.detect import DetectParams, detect

        params = DetectParams(top_k=max(k, 25))
        if vod.proxy_path:
            found = detect(vod.proxy_path, vod.duration_sec, vod.chat_path, params)
        else:
            from vodcut.media.ffmpeg import build_proxy

            with tempfile.TemporaryDirectory() as tmp:
                proxy = build_proxy(vod.video_path, Path(tmp) / "proxy.mkv")  # type: ignore[arg-type]
                found = detect(proxy, vod.duration_sec, vod.chat_path, params)
        return [(c.vod_start_sec, c.vod_end_sec) for c in found], time.monotonic() - t0, "detect"
    ranked = sorted(cands, key=lambda c: c.rank)
    return [(c.vod_start_sec, c.vod_end_sec) for c in ranked], 0.0, "precomputed"


def _stage2(
    cands: list[EvalCandidate], k: int, curator: Any
) -> tuple[list[Interval], dict[str, Any]]:
    from vodcut.agent.auto_curator import CandidateBrief
    from vodcut.media.chunker import phrase_lines

    briefs = [
        CandidateBrief(
            candidate_id=c.candidate_id,
            rank=c.rank,
            score=c.score,
            reason=c.reason,
            vod_start_sec=c.vod_start_sec,
            slice_duration_sec=c.slice_duration_sec,
            core_start=max(0.0, c.vod_start_sec - c.slice_start_sec),
            core_end=min(c.slice_duration_sec, c.vod_end_sec - c.slice_start_sec),
            lines=phrase_lines(c.words),
            peak_sec=(
                None
                if c.vod_peak_sec is None
                else min(c.slice_duration_sec, max(0.0, c.vod_peak_sec - c.slice_start_sec))
            ),
        )
        for c in cands
        if c.words
    ]
    by_id = {c.candidate_id: c for c in cands}
    res = curator.curate(briefs, n=k)
    preds = [
        (
            by_id[x.candidate_id].slice_start_sec + x.start_sec,
            by_id[x.candidate_id].slice_start_sec + x.end_sec,
        )
        for x in res.clips
    ]
    return preds, res.to_info()


def run_eval(
    dataset_path: str | Path,
    k: int = 10,
    use_llm: bool = False,
    curator: Any = None,
    top_gt: int = 10,
    price_in_per_m: float = 0.0,
    price_out_per_m: float = 0.0,
) -> dict[str, Any]:
    ds = load_dataset(dataset_path)
    if use_llm and curator is None:
        from vodcut.agent.auto_curator import AutoCurator

        curator = AutoCurator()
    per_vod: list[dict[str, Any]] = []
    tok_in = tok_out = 0
    for vod in ds.vods:
        cands = vod.load_candidates()
        preds1, lat1, mode1 = _stage1(vod, cands, k)
        row: dict[str, Any] = {
            "name": vod.name,
            "stage1": score_predictions(preds1, vod.ground_truth_clips, k, top_gt),
            "stage1_latency_sec": round(lat1, 2),
            "stage1_source": mode1,
            "stage2": None,
        }
        if vod.duration_sec and lat1 > 0:
            row["stage1_realtime_factor"] = round(vod.duration_sec / lat1, 1)
        if use_llm and cands:
            preds2, info = _stage2(cands, k, curator)
            row["stage2"] = score_predictions(preds2, vod.ground_truth_clips, k, top_gt)
            row["stage2_llm"] = info
            tok_in += info["prompt_tokens"]
            tok_out += info["completion_tokens"]
        per_vod.append(row)
    s1 = [r["stage1"] for r in per_vod]
    s2 = [r["stage2"] for r in per_vod if r["stage2"]]
    summary = {
        "stage1": {m: round(_mean(s1, m), 4) for m in ("precision", "recall", "hit_rate")},
        "stage2": {m: round(_mean(s2, m), 4) for m in ("precision", "recall", "hit_rate")}
        if s2
        else None,
        "stage1_latency_sec": round(sum(r["stage1_latency_sec"] for r in per_vod), 2),
        "stage2_latency_sec": round(
            sum((r.get("stage2_llm") or {}).get("latency_sec", 0.0) for r in per_vod), 2
        ),
        "prompt_tokens": tok_in,
        "completion_tokens": tok_out,
        "cost_usd": round(tok_in / 1e6 * price_in_per_m + tok_out / 1e6 * price_out_per_m, 4),
    }
    return {"dataset": ds.name, "k": k, "top_gt": top_gt, "vods": per_vod, "summary": summary}


def print_report(result: dict[str, Any], console: Any = None) -> None:
    from rich.console import Console
    from rich.table import Table

    console = console or Console()
    k = result["k"]
    s = result["summary"]
    t = Table(title=f"vodcut eval · {result['dataset']} · K={k}")
    t.add_column("metric")
    t.add_column("Stage 1 (DSP)", justify="right")
    t.add_column("Stage 1+2 (DSP+LLM)", justify="right")
    for m in ("hit_rate", "precision", "recall"):
        v2 = f"{s['stage2'][m]:.3f}" if s["stage2"] else "-"
        t.add_row(f"{m}@{k}", f"{s['stage1'][m]:.3f}", v2)
    t.add_row(
        "latency (s)",
        f"{s['stage1_latency_sec']:.1f}",
        f"{s['stage2_latency_sec']:.1f}" if s["stage2"] else "-",
    )
    t.add_row(
        "LLM tokens in/out",
        "-",
        f"{s['prompt_tokens']}/{s['completion_tokens']}" if s["stage2"] else "-",
    )
    console.print(t)
