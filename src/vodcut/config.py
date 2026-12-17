"""Environment-driven configuration (pydantic-settings).

Every field can be set through the environment variable named in its ``validation_alias``.
Settings are read once per process via :func:`get_settings`; tests construct ``Settings(...)``
directly with field names (``populate_by_name=True``).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # --- Client ---------------------------------------------------------------------------
    server_url: str = Field("http://localhost:8000", validation_alias="VODCUT_SERVER_URL")
    api_key: str = Field("", validation_alias="VODCUT_API_KEY")

    # --- Server ---------------------------------------------------------------------------
    host: str = Field("0.0.0.0", validation_alias="VODCUT_HOST")
    port: int = Field(8000, validation_alias="VODCUT_PORT")
    data_dir: Path = Field(Path("data"), validation_alias="VODCUT_DATA_DIR")
    ttl_hours: float = Field(72.0, validation_alias="VODCUT_TTL_HOURS")
    gc_interval_sec: float = Field(3600.0, validation_alias="VODCUT_GC_INTERVAL_SEC")
    max_transcribe_workers: int = Field(1, validation_alias="VODCUT_MAX_TRANSCRIBE_WORKERS")
    max_render_workers: int = Field(1, validation_alias="VODCUT_MAX_RENDER_WORKERS")
    max_upload_mb: int = Field(4096, validation_alias="VODCUT_MAX_UPLOAD_MB")
    font_path: Path | None = Field(None, validation_alias="VODCUT_FONT_PATH")

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    # --- Detection defaults ---------------------------------------------------------------
    top_k: int = Field(25, validation_alias="VODCUT_TOP_K")
    # Asymmetric padding: the lead-up before a reaction matters more than the tail after it.
    slice_pad_before_sec: float = Field(20.0, validation_alias="VODCUT_SLICE_PAD_BEFORE_SEC")
    slice_pad_after_sec: float = Field(5.0, validation_alias="VODCUT_SLICE_PAD_AFTER_SEC")
    pre_roll_sec: float = Field(8.0, validation_alias="VODCUT_PRE_ROLL_SEC")

    # --- Rendering ------------------------------------------------------------------------
    overlay_fps: int = Field(30, validation_alias="VODCUT_OVERLAY_FPS")
    # Caption line centre as a fraction of video height (750/1920 → visible band 691–827 px).
    caption_center: float = Field(750 / 1920, validation_alias="VODCUT_CAPTION_CENTER")
    render_crf: int = Field(20, validation_alias="VODCUT_RENDER_CRF")
    render_preset: str = Field("veryfast", validation_alias="VODCUT_RENDER_PRESET")

    # Advanced voice FX defaults (not exposed on the MCP surface; REST can override).
    voice_fx_edge_mode: Literal["end", "start", "both"] = Field(
        "end", validation_alias="VODCUT_VOICE_FX_EDGE_MODE"
    )
    voice_fx_edge_words: int = Field(2, validation_alias="VODCUT_VOICE_FX_EDGE_WORDS")
    voice_fx_pitch_semitones: float = Field(-3.0, validation_alias="VODCUT_VOICE_FX_PITCH")
    voice_fx_speed: float = Field(1.0, validation_alias="VODCUT_VOICE_FX_SPEED")

    # --- Whisper (CPU by default so it never fights the LLM for VRAM) ----------------------
    whisper_model: str = Field("small.en", validation_alias="WHISPER_MODEL")
    whisper_device: Literal["cpu", "cuda", "auto"] = Field("cpu", validation_alias="WHISPER_DEVICE")
    whisper_compute_type: str = Field("int8", validation_alias="WHISPER_COMPUTE_TYPE")
    whisper_beam_size: int = Field(5, validation_alias="WHISPER_BEAM_SIZE")

    # --- LLM curator (OpenAI-compatible: Basalt / Qwen, OpenAI, vLLM, llama.cpp...) --------
    openai_base_url: str | None = Field(None, validation_alias="OPENAI_BASE_URL")
    openai_api_key: str = Field("sk-local", validation_alias="OPENAI_API_KEY")
    openai_model: str = Field("Qwen4-35B-A3B", validation_alias="OPENAI_MODEL")
    openai_timeout_sec: float = Field(300.0, validation_alias="OPENAI_TIMEOUT_SEC")
    llm_temperature: float = Field(0.3, validation_alias="VODCUT_LLM_TEMPERATURE")

    # --- Optional S3 export ---------------------------------------------------------------
    s3_bucket: str = Field("", validation_alias="VODCUT_S3_BUCKET")
    s3_prefix: str = Field("vodcut/", validation_alias="VODCUT_S3_PREFIX")
    s3_region: str | None = Field(None, validation_alias="VODCUT_S3_REGION")
    s3_endpoint_url: str | None = Field(None, validation_alias="VODCUT_S3_ENDPOINT_URL")
    s3_url_expiry_sec: int = Field(7 * 24 * 3600, validation_alias="VODCUT_S3_URL_EXPIRY_SEC")

    @property
    def db_path(self) -> Path:
        return self.data_dir / "vodcut.db"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
