"""Local filesystem layout + optional S3 export (boto3 imported lazily, only when configured)."""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path

from vodcut.config import Settings

log = logging.getLogger(__name__)
_SAFE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def slugify(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:max_len].rstrip("_") or "clip"


class Storage:
    """``<data_dir>/jobs/<job_id>/{proxy.mkv, chat.json, slices/, renders/}``."""

    def __init__(self, jobs_dir: str | Path) -> None:
        self.root = Path(jobs_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def _check(self, *ids: str) -> None:
        for i in ids:
            if not _SAFE.match(i):
                raise ValueError(f"unsafe id {i!r}")

    def job_dir(self, job_id: str) -> Path:
        self._check(job_id)
        d = self.root / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def proxy_path(self, job_id: str, suffix: str = ".mkv") -> Path:
        return self.job_dir(job_id) / f"proxy{suffix}"

    def chat_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "chat.json"

    def slice_path(self, job_id: str, cid: str, suffix: str = ".mp4") -> Path:
        self._check(cid)
        d = self.job_dir(job_id) / "slices"
        d.mkdir(exist_ok=True)
        return d / f"{cid}{suffix}"

    def render_path(self, job_id: str, render_id: str) -> Path:
        self._check(render_id)
        d = self.job_dir(job_id) / "renders"
        d.mkdir(exist_ok=True)
        return d / f"{render_id}.mp4"

    def delete_job(self, job_id: str) -> int:
        """Remove a job's directory; returns bytes freed."""
        self._check(job_id)
        d = self.root / job_id
        if not d.exists():
            return 0
        freed = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        shutil.rmtree(d, ignore_errors=True)
        return freed


class S3Exporter:
    """Uploads finished clips and returns presigned URLs. Disabled unless VODCUT_S3_BUCKET."""

    def __init__(self, settings: Settings) -> None:
        self.bucket = settings.s3_bucket
        self.prefix = settings.s3_prefix
        self.expiry = settings.s3_url_expiry_sec
        self._settings = settings
        self._client = None

    @property
    def enabled(self) -> bool:
        return bool(self.bucket)

    def _get_client(self):
        if self._client is None:
            try:
                import boto3
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "VODCUT_S3_BUCKET is set but boto3 is missing: pip install 'vodcut[s3]'"
                ) from exc
            self._client = boto3.client(
                "s3",
                region_name=self._settings.s3_region,
                endpoint_url=self._settings.s3_endpoint_url,
            )
        return self._client

    def upload(self, path: Path, key: str) -> str:
        client = self._get_client()
        full_key = f"{self.prefix}{key}"
        client.upload_file(str(path), self.bucket, full_key, ExtraArgs={"ContentType": "video/mp4"})
        return client.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": full_key}, ExpiresIn=self.expiry
        )
