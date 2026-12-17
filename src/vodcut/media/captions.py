"""Headless "Pepper" caption renderer (Pillow RGBA strips, no browser).

Only a compact transparent horizontal strip (``width × 0.16·height``) is rasterised; FFmpeg
overlays it at ``y = caption_center·height − strip_h/2`` (750 px on 1920). Frames are keyed by
``(segment_idx, active_word_idx, anim_step)`` so identical frames are rendered once and the
raw RGBA bytes are reused (an LRU keeps memory bounded on long clips).

Layer order per frame (bottom → top):
    blurred drop shadow of non-highlighted words → rounded pill (active word, pop-scaled)
    → black outline of every glyph → white fill of every glyph
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from vodcut.media.chunker import active_at
from vodcut.models import CaptionSegment, CaptionStyle

_PKG_FONT = Path(__file__).resolve().parent.parent / "_assets" / "fonts" / "Anton-Regular.ttf"
_REPO_FONT = Path(__file__).resolve().parents[3] / "assets" / "fonts" / "Anton-Regular.ttf"
_SYSTEM_FALLBACKS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
)


def resolve_font_path(explicit: str | Path | None = None) -> Path | None:
    """VODCUT_FONT_PATH / explicit → bundled Anton → repo Anton → DejaVu Bold → None."""
    import os

    candidates: list[str | Path] = []
    if explicit:
        candidates.append(explicit)
    if env := os.environ.get("VODCUT_FONT_PATH"):
        candidates.append(env)
    candidates += [_PKG_FONT, _REPO_FONT, *_SYSTEM_FALLBACKS]
    for c in candidates:
        p = Path(c)
        if p.is_file():
            return p
    return None


@lru_cache(maxsize=64)
def _load_font(path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if path:
        return ImageFont.truetype(path, size=size)
    return ImageFont.load_default(size=size)


def hex_to_rgba(value: str, alpha: int = 255) -> tuple[int, int, int, int]:
    v = value.lstrip("#")
    return int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16), alpha


# ------------------------------------------------------------------------------------------
# Pop animation
# ------------------------------------------------------------------------------------------
def _ease_in_out_cubic(x: float) -> float:
    return 4 * x**3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def pop_scale(progress: float, keyframes: Sequence[tuple[float, float]]) -> float:
    """Scale at normalised ``progress`` ∈ [0, 1] with cubic easing between keyframes."""
    if progress <= keyframes[0][0]:
        return keyframes[0][1]
    for (t0, s0), (t1, s1) in pairwise(keyframes):
        if progress <= t1:
            x = (progress - t0) / (t1 - t0) if t1 > t0 else 1.0
            return s0 + (s1 - s0) * _ease_in_out_cubic(x)
    return keyframes[-1][1]


# ------------------------------------------------------------------------------------------
# Layout
# ------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _WordBox:
    text: str
    x: float  # left edge of first glyph at base size
    width: float


@dataclass(frozen=True)
class _LineLayout:
    font_size: int
    words: tuple[_WordBox, ...]
    baseline: float
    cap_height: float


class CaptionRenderer:
    """Renders Pepper caption strips for a list of caption segments."""

    def __init__(
        self,
        segments: Sequence[CaptionSegment],
        video_width: int,
        video_height: int,
        style: CaptionStyle | None = None,
        fps: int = 30,
        cache_size: int = 48,
    ) -> None:
        self.segments = list(segments)
        self.style = style or CaptionStyle()
        self.fps = fps
        self.width = video_width
        self.strip_height = max(8, int(video_height * self.style.strip_height_ratio))
        self.y_offset = int(video_height * self.style.vertical_offset) - self.strip_height // 2
        self.base_font_size = max(8, int(video_height * self.style.font_size_ratio))
        fp = resolve_font_path(self.style.font_path)
        self.font_path = str(fp) if fp else None
        self._layouts: dict[int, _LineLayout] = {}
        self._shadows: dict[tuple[int, int], Image.Image] = {}
        self._cache: OrderedDict[tuple[int, int, int], bytes] = OrderedDict()
        self._cache_size = cache_size
        self._blank = bytes(self.width * self.strip_height * 4)
        self.cache_hits = 0
        self.cache_misses = 0

    # --- fonts / text metrics -----------------------------------------------------------
    def _font(self, size: int):
        return _load_font(self.font_path, max(4, size))

    def _text(self, word: str) -> str:
        return word.upper() if self.style.uppercase else word

    def _word_width(self, text: str, size: int) -> float:
        font = self._font(size)
        ls = self.style.letter_spacing_em * size
        return sum(font.getlength(ch) for ch in text) + ls * max(0, len(text) - 1)

    def _cap_height(self, size: int) -> float:
        bbox = self._font(size).getbbox("H", anchor="ls")
        return float(-bbox[1])

    def layout(self, seg_idx: int) -> _LineLayout:
        if seg_idx in self._layouts:
            return self._layouts[seg_idx]
        seg = self.segments[seg_idx]
        texts = [self._text(w.word) for w in seg.words]
        size = self.base_font_size
        max_w = self.width * self.style.max_line_width_ratio
        while True:
            space = self._font(size).getlength(" ") + self.style.word_spacing_em * size
            widths = [self._word_width(t, size) for t in texts]
            total = sum(widths) + space * max(0, len(texts) - 1)
            # Keep room for the pill's horizontal padding at the line edges.
            total_with_pad = total + 2 * self.style.pill_pad_x_em * size
            if total_with_pad <= max_w or size <= 12:
                break
            size = max(12, int(size * max_w / total_with_pad) - 1)
        x = (self.width - total) / 2
        boxes = []
        for t, w in zip(texts, widths, strict=True):
            boxes.append(_WordBox(text=t, x=x, width=w))
            x += w + space
        cap = self._cap_height(size)
        baseline = self.strip_height / 2 + cap / 2
        lay = _LineLayout(font_size=size, words=tuple(boxes), baseline=baseline, cap_height=cap)
        self._layouts[seg_idx] = lay
        return lay

    # --- frame keys ---------------------------------------------------------------------
    def frame_key(self, t: float) -> tuple[int, int, int] | None:
        hit = active_at(self.segments, t)
        if hit is None:
            return None
        seg_idx, word_idx = hit
        if word_idx < 0:
            return seg_idx, -1, 0
        w = self.segments[seg_idx].words[word_idx]
        steps = self.style.anim_steps
        progress = (t - w.start) / self.style.pop_duration_sec if self.style.pop_duration_sec else 1
        step = steps if progress >= 1.0 else max(0, min(steps, int(progress * steps)))
        return seg_idx, word_idx, step

    def scale_for_step(self, step: int) -> float:
        return pop_scale(step / self.style.anim_steps, self.style.pop_keyframes)

    # --- drawing ------------------------------------------------------------------------
    def _draw_word(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        x: float,
        baseline: float,
        size: int,
        fill,
        stroke_w: int,
        stroke_fill,
        outline_only: bool,
    ) -> None:
        font = self._font(size)
        ls = self.style.letter_spacing_em * size
        cx = x
        for ch in text:
            if outline_only:
                draw.text(
                    (cx, baseline),
                    ch,
                    font=font,
                    fill=stroke_fill,
                    anchor="ls",
                    stroke_width=stroke_w,
                    stroke_fill=stroke_fill,
                )
            else:
                draw.text((cx, baseline), ch, font=font, fill=fill, anchor="ls")
            cx += font.getlength(ch) + ls

    def _shadow_layer(self, seg_idx: int, active_idx: int) -> Image.Image:
        key = (seg_idx, active_idx)
        if key in self._shadows:
            return self._shadows[key]
        lay = self.layout(seg_idx)
        st = self.style
        layer = Image.new("RGBA", (self.width, self.strip_height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        stroke_w = max(2, int(lay.font_size * st.stroke_ratio))
        shadow_w = max(2, int(stroke_w * st.shadow_scale))
        dy = st.shadow_offset_em * lay.font_size
        shadow_rgba = hex_to_rgba(st.shadow_color, 170)
        for i, wb in enumerate(lay.words):
            if i == active_idx:
                continue
            self._draw_word(
                draw, wb.text, wb.x, lay.baseline + dy, lay.font_size,
                shadow_rgba, shadow_w, shadow_rgba, outline_only=True,
            )  # fmt: skip
        layer = layer.filter(ImageFilter.GaussianBlur(radius=max(1.0, stroke_w * 0.6)))
        if len(self._shadows) > 16:
            self._shadows.pop(next(iter(self._shadows)))
        self._shadows[key] = layer
        return layer

    def render_image(self, seg_idx: int, active_idx: int, step: int) -> Image.Image:
        """Rasterise one strip frame (uncached)."""
        st = self.style
        lay = self.layout(seg_idx)
        img = self._shadow_layer(seg_idx, active_idx).copy()
        draw = ImageDraw.Draw(img)
        size = lay.font_size
        stroke_w = max(2, int(size * st.stroke_ratio))
        white = hex_to_rgba(st.text_color)
        black = hex_to_rgba(st.outline_color)

        # Per-word geometry; the active word is re-rasterised at the popped size so it stays
        # crisp (no bitmap scaling), centred on its rest position.
        placed: list[tuple[str, float, float, int]] = []  # text, x, baseline, size
        for i, wb in enumerate(lay.words):
            if i == active_idx:
                scale = self.scale_for_step(step)
                a_size = max(4, round(size * scale))
                a_width = self._word_width(wb.text, a_size)
                cx = wb.x + wb.width / 2
                cap_mid = lay.baseline - lay.cap_height / 2
                a_cap = self._cap_height(a_size)
                placed.append((wb.text, cx - a_width / 2, cap_mid + a_cap / 2, a_size))
                # Pill behind everything (scaled around the word's centre).
                # Padding is measured from the outside of the glyph outline, otherwise the
                # thick stroke swallows the pill.
                a_stroke = max(2, int(a_size * st.stroke_ratio))
                pad_x = st.pill_pad_x_em * size * scale + a_stroke
                pad_y = st.pill_pad_y_em * size * scale + a_stroke
                radius = st.pill_radius_em * size * scale
                x0 = cx - a_width / 2 - pad_x
                x1 = cx + a_width / 2 + pad_x
                y0 = cap_mid - a_cap / 2 - pad_y
                y1 = cap_mid + a_cap / 2 + pad_y
                draw.rounded_rectangle(
                    (x0, y0, x1, y1), radius=radius, fill=hex_to_rgba(st.pill_color)
                )
            else:
                placed.append((wb.text, wb.x, lay.baseline, size))

        for text, x, base, sz in placed:  # outline pass
            sw = max(2, int(sz * st.stroke_ratio)) if sz != size else stroke_w
            self._draw_word(draw, text, x, base, sz, black, sw, black, outline_only=True)
        for text, x, base, sz in placed:  # fill pass
            self._draw_word(draw, text, x, base, sz, white, 0, None, outline_only=False)
        return img

    def frame_bytes(self, t: float) -> bytes:
        key = self.frame_key(t)
        if key is None:
            self.cache_hits += 1
            return self._blank
        cached = self._cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            self._cache.move_to_end(key)
            return cached
        self.cache_misses += 1
        data = self.render_image(*key).tobytes()
        self._cache[key] = data
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return data

    def frame_count(self, duration_sec: float) -> int:
        return max(1, math.ceil(duration_sec * self.fps - 1e-9))

    def iter_frames(self, duration_sec: float) -> Iterator[bytes]:
        """Exactly ``ceil(duration·fps)`` frames; frame i is sampled at ``i / fps``."""
        for i in range(self.frame_count(duration_sec)):
            yield self.frame_bytes(i / self.fps)

    def preview_frame(self, t: float) -> Image.Image:
        key = self.frame_key(t)
        if key is None:
            return Image.new("RGBA", (self.width, self.strip_height), (0, 0, 0, 0))
        return self.render_image(*key)
