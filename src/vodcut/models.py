"""Shared Pydantic models.

Timebase contract
-----------------
* ``vod_*`` fields are absolute positions in the original VOD. They are read-only and used for
  display and evals only.
* Everything else (``WordTimestamp.start/end``, ``ClipSpec.start_sec/end_sec``, render ranges)
  is **slice-relative**: ``0.0`` is the first frame of the uploaded lossless slice.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

PILL_PRESETS: dict[str, str] = {
    "red": "#C8392C",
    "blue": "#2C8EC8",
    "green": "#2CC879",
    "amber": "#C8A02C",
    "purple": "#9B2CC8",
}
PillColorName = Literal["red", "blue", "green", "amber", "purple"]
DEFAULT_PILL_COLOR = "purple"
# Caption line centre as a fraction of video height. 750 px on 1920 puts the *visible* caption
# (outline, descenders, drop shadow, pop overshoot: ~127 px) inside the 691–827 px band.
DEFAULT_CAPTION_CENTER = 750 / 1920
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def resolve_pill_color(value: str) -> str:
    """Map a preset name or ``#RRGGBB`` string to a ``#RRGGBB`` string."""
    v = value.strip()
    if v.lower() in PILL_PRESETS:
        return PILL_PRESETS[v.lower()]
    if _HEX_RE.match(v):
        return v.upper()
    raise ValueError(
        f"pill_color must be one of {sorted(PILL_PRESETS)} or '#RRGGBB', got {value!r}"
    )


# ------------------------------------------------------------------------------------------
# Status enums
# ------------------------------------------------------------------------------------------
class JobStatus(StrEnum):
    AWAITING_PROXY = "awaiting_proxy"
    DETECTING = "detecting"
    AWAITING_SLICES = "awaiting_slices"
    TRANSCRIBING = "transcribing"
    READY = "ready"
    FAILED = "failed"
    EXPIRED = "expired"


class CandidateStatus(StrEnum):
    AWAITING_SLICE = "awaiting_slice"
    TRANSCRIBING = "transcribing"
    TRANSCRIBED = "transcribed"
    SKIPPED = "skipped"
    FAILED = "failed"


class RenderStatus(StrEnum):
    QUEUED = "queued"
    RENDERING = "rendering"
    DONE = "done"
    FAILED = "failed"


# ------------------------------------------------------------------------------------------
# Words / captions
# ------------------------------------------------------------------------------------------
class WordTimestamp(BaseModel):
    """One transcribed word. Times are slice-relative seconds."""

    word: str
    start: float
    end: float
    prob: float = 1.0


class CaptionSegment(BaseModel):
    """One on-screen caption line (1–3 words)."""

    words: list[WordTimestamp]
    start: float
    end: float

    @property
    def text(self) -> str:
        return " ".join(w.word for w in self.words)


class CaptionStyle(BaseModel):
    """Pepper preset. Sizes are fractions of video height / font size so any resolution works."""

    font_path: str | None = None
    font_size_ratio: float = 0.045
    letter_spacing_em: float = 0.02
    word_spacing_em: float = 0.16
    uppercase: bool = True
    text_color: str = "#FFFFFF"
    outline_color: str = "#000000"
    shadow_color: str = "#000000"
    pill_color: str = PILL_PRESETS[DEFAULT_PILL_COLOR]
    stroke_ratio: float = 0.10
    shadow_offset_em: float = 0.05
    shadow_scale: float = 1.5
    pill_pad_x_em: float = 0.20
    pill_pad_y_em: float = 0.08
    pill_radius_em: float = 0.16
    pop_duration_sec: float = 0.16
    pop_keyframes: tuple[tuple[float, float], ...] = ((0.0, 0.95), (0.55, 1.035), (1.0, 1.0))
    anim_steps: int = 8
    strip_height_ratio: float = 0.16
    vertical_offset: float = DEFAULT_CAPTION_CENTER
    max_line_width_ratio: float = 0.90

    @field_validator("pill_color")
    @classmethod
    def _pill(cls, v: str) -> str:
        return resolve_pill_color(v)


class ChunkerConfig(BaseModel):
    gap_split_sec: float = 0.45
    min_chars: int = 5
    max_chars: int = 18
    max_words: int = 3
    max_lines: int = 1
    gap_free: bool = True
    gap_free_join_sec: float = 0.35


# ------------------------------------------------------------------------------------------
# Voice FX / render config
# ------------------------------------------------------------------------------------------
class VoiceFxConfig(BaseModel):
    enabled: bool = False
    edge_mode: Literal["end", "start", "both"] = "end"
    edge_words: int = Field(2, ge=1, le=6)
    pitch_semitones: float = Field(-3.0, ge=-12.0, le=12.0)
    speed_factor: float = Field(1.0, ge=0.5, le=2.0)
    crossfade_sec: float = Field(0.04, ge=0.0, le=0.2)
    gap_split_sec: float = 0.45


class RenderConfig(BaseModel):
    pill_color: str = DEFAULT_PILL_COLOR
    caption_center: float = Field(DEFAULT_CAPTION_CENTER, gt=0.05, lt=0.95)
    voice_fx: VoiceFxConfig = Field(default_factory=VoiceFxConfig)
    overlay_fps: int = 30
    crf: int = 20
    preset: str = "veryfast"
    snap_to_words: bool = True

    @field_validator("pill_color")
    @classmethod
    def _pill(cls, v: str) -> str:
        resolve_pill_color(v)
        return v


# ------------------------------------------------------------------------------------------
# Detection
# ------------------------------------------------------------------------------------------
class DetectedCandidate(BaseModel):
    rank: int
    vod_start_sec: float
    vod_end_sec: float
    slice_start_sec: float
    slice_end_sec: float
    score: float
    reason: str
    signal_scores: dict[str, float]
    vod_peak_sec: float | None = None  # strongest moment (usually the reaction)


# ------------------------------------------------------------------------------------------
# API / MCP payloads
# ------------------------------------------------------------------------------------------
class ClipSpec(BaseModel):
    """One clip to render. start/end are slice-relative seconds (None = auto)."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(description="Candidate id, e.g. 'c03'.")
    start_sec: float | None = Field(None, description="Slice-relative start (s). Omit for auto.")
    end_sec: float | None = Field(None, description="Slice-relative end (s). Omit for auto.")
    title: str = Field("", max_length=80, description="Short punchy title.")
    pill_color: PillColorName = DEFAULT_PILL_COLOR
    voice_fx: bool = Field(False, description="Pitch-down sentence endings. Off by default.")


class JobCreate(BaseModel):
    source_name: str = Field(min_length=1, max_length=255)
    duration_sec: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0)
    whisper_prompt: str = Field("", max_length=1000)


class RenderRequest(BaseModel):
    """REST render request: ClipSpec + the advanced voice-FX knobs hidden from MCP."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    start_sec: float | None = None
    end_sec: float | None = None
    title: str = Field("", max_length=80)
    pill_color: str = DEFAULT_PILL_COLOR
    voice_fx: bool = False
    voice_fx_edge_mode: Literal["end", "start", "both"] | None = None
    voice_fx_edge_words: int | None = Field(None, ge=1, le=6)
    voice_fx_pitch_semitones: float | None = Field(None, ge=-12, le=12)
    voice_fx_speed: float | None = Field(None, ge=0.5, le=2.0)

    @field_validator("pill_color")
    @classmethod
    def _pill(cls, v: str) -> str:
        resolve_pill_color(v)
        return v


class AutoCurateRequest(BaseModel):
    clips: int = Field(10, ge=1, le=15)
    pill_color: str = DEFAULT_PILL_COLOR
    allow_voice_fx: bool = False

    @field_validator("pill_color")
    @classmethod
    def _pill(cls, v: str) -> str:
        resolve_pill_color(v)
        return v
