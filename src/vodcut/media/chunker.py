"""Pepper-style caption chunker.

Three passes, mirroring tscaps' Pepper preset:

1. **Boundary pass** – split the word stream into phrases at silence gaps (> ``gap_split_sec``)
   and after sentence-ending punctuation (``. ! ?``).
2. **Character-limit pass** – partition every phrase into single-line segments of 1–3 words
   whose joined length falls in ``[min_chars, max_chars]`` using an exact dynamic program
   (a single over-long word is kept on its own). Tiny orphans are penalised.
3. **Gap-free pass** – stretch each word's end to the next word's start inside a segment, and
   across segments separated by less than ``gap_free_join_sec``, so the highlight pill never
   flickers off mid-sentence.
"""

from __future__ import annotations

from collections.abc import Sequence

from vodcut.models import CaptionSegment, ChunkerConfig, WordTimestamp

SENTENCE_END = (".", "!", "?", "…")


def ends_sentence(word: str) -> bool:
    return word.rstrip("\"')]}»”’").endswith(SENTENCE_END)


def split_phrases(
    words: Sequence[WordTimestamp], gap_split_sec: float = 0.45
) -> list[list[WordTimestamp]]:
    """Boundary pass: split at silences and sentence-ending punctuation."""
    phrases: list[list[WordTimestamp]] = []
    current: list[WordTimestamp] = []
    for i, w in enumerate(words):
        current.append(w)
        is_last = i == len(words) - 1
        gap = (words[i + 1].start - w.end) if not is_last else 0.0
        if is_last or gap > gap_split_sec or ends_sentence(w.word):
            phrases.append(current)
            current = []
    return phrases


def phrase_lines(
    words: Sequence[WordTimestamp], gap_split_sec: float = 0.45
) -> list[tuple[float, float, str]]:
    """``(start, end, text)`` per sentence/phrase — compact transcript for LLMs and MCP."""
    return [
        (p[0].start, p[-1].end, " ".join(w.word for w in p))
        for p in split_phrases(words, gap_split_sec)
    ]


def _group_len(words: Sequence[WordTimestamp]) -> int:
    return sum(len(w.word) for w in words) + max(0, len(words) - 1)


def _group_cost(words: Sequence[WordTimestamp], cfg: ChunkerConfig, is_last: bool) -> float:
    n = len(words)
    length = _group_len(words)
    if n > 1 and length > cfg.max_chars:
        return float("inf")
    cost = 0.0
    if length < cfg.min_chars:
        # Short groups are allowed only when unavoidable; orphans at phrase end cost extra.
        cost += 60.0 + 8.0 * (cfg.min_chars - length) ** 2
        if is_last and n == 1:
            cost += 40.0
    if n == 1 and length <= cfg.max_chars:
        cost += 6.0  # Pepper prefers 2–3 words per screen.
    # Balanced, well-filled lines: penalise unused width quadratically.
    slack = max(0, cfg.max_chars - length)
    cost += 0.35 * slack**2
    return cost


def partition_phrase(
    phrase: Sequence[WordTimestamp], cfg: ChunkerConfig
) -> list[list[WordTimestamp]]:
    """Optimal (min-cost) partition of one phrase into 1..max_words word groups."""
    n = len(phrase)
    if n == 0:
        return []
    best = [float("inf")] * (n + 1)
    back = [0] * (n + 1)
    best[0] = 0.0
    for i in range(1, n + 1):
        for k in range(1, min(cfg.max_words, i) + 1):
            group = phrase[i - k : i]
            c = _group_cost(group, cfg, is_last=(i == n))
            if best[i - k] + c < best[i]:
                best[i] = best[i - k] + c
                back[i] = k
        if best[i] == float("inf"):  # only possible if every option overflowed: force a solo
            best[i] = best[i - 1] + 1000.0
            back[i] = 1
    groups: list[list[WordTimestamp]] = []
    i = n
    while i > 0:
        k = back[i]
        groups.append(list(phrase[i - k : i]))
        i -= k
    groups.reverse()
    return groups


def chunk_words(
    words: Sequence[WordTimestamp],
    cfg: ChunkerConfig | None = None,
    uppercase: bool = True,
) -> list[CaptionSegment]:
    """Full Pepper chunker: boundary pass → DP char-limit pass → gap-free pass."""
    cfg = cfg or ChunkerConfig()
    clean = [w for w in words if w.word.strip()]
    if not clean:
        return []
    copies = [
        WordTimestamp(
            word=w.word.strip().upper() if uppercase else w.word.strip(),
            start=w.start,
            end=max(w.end, w.start),
            prob=w.prob,
        )
        for w in clean
    ]
    segments: list[CaptionSegment] = []
    for phrase in split_phrases(copies, cfg.gap_split_sec):
        for group in partition_phrase(phrase, cfg):
            segments.append(CaptionSegment(words=group, start=group[0].start, end=group[-1].end))
    if cfg.gap_free:
        apply_gap_free(segments, cfg.gap_free_join_sec)
    return segments


def apply_gap_free(segments: list[CaptionSegment], join_sec: float = 0.35) -> None:
    """In-place: close intra-segment gaps and short inter-segment gaps."""
    for si, seg in enumerate(segments):
        for wi in range(len(seg.words) - 1):
            cur, nxt = seg.words[wi], seg.words[wi + 1]
            if nxt.start > cur.end:
                cur.end = nxt.start
        if si + 1 < len(segments):
            nxt_seg = segments[si + 1]
            gap = nxt_seg.start - seg.end
            if 0 < gap < join_sec:
                seg.words[-1].end = nxt_seg.start
        seg.start = seg.words[0].start
        seg.end = max(seg.words[-1].end, seg.start)


def active_at(segments: Sequence[CaptionSegment], t: float) -> tuple[int, int] | None:
    """Return ``(segment_idx, active_word_idx)`` at time ``t``.

    ``active_word_idx`` is -1 when the segment is on screen but no word is being spoken.
    Returns ``None`` when no caption should be visible.
    """
    lo, hi = 0, len(segments) - 1
    found = -1
    while lo <= hi:  # last segment whose start <= t
        mid = (lo + hi) // 2
        if segments[mid].start <= t:
            found = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if found < 0:
        return None
    seg = segments[found]
    if t >= seg.end:
        return None
    active = -1
    for wi, w in enumerate(seg.words):
        if w.start <= t < w.end:
            active = wi
    return found, active
