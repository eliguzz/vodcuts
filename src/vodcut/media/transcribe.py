"""Stage 2: word-level transcription with faster-whisper (lazy import, CPU int8 by default)."""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from vodcut.models import WordTimestamp

_PUNCT_ONLY = re.compile(r"^[\s\.,!?;:…\-–—\"'’”“)\]}]+$")
_OPENERS = re.compile(r"^[\s\"'“‘(\[{¿¡]+$")
_WS = re.compile(r"\s+")


def clean_words(raw: Iterable[WordTimestamp]) -> list[WordTimestamp]:
    """Normalise whitespace, drop empties, glue punctuation onto neighbours, fix ordering.

    * ``["wait", ",", "what", "?"]`` → ``["wait,", "what?"]``
    * opening quotes/brackets are glued onto the *following* word.
    """
    out: list[WordTimestamp] = []
    pending_prefix = ""
    for w in raw:
        text = _WS.sub(" ", w.word).strip()
        if not text:
            continue
        if _OPENERS.match(text):
            pending_prefix += text
            continue
        if _PUNCT_ONLY.match(text) and out:
            prev = out[-1]
            prev.word = prev.word + text.replace(" ", "")
            prev.end = max(prev.end, w.end)
            continue
        start = max(0.0, w.start)
        end = max(start, w.end)
        if out and start < out[-1].start:  # whisper occasionally emits non-monotonic starts
            start = out[-1].start
            end = max(end, start)
        out.append(
            WordTimestamp(
                word=pending_prefix + text.replace(" ", ""), start=start, end=end, prob=w.prob
            )
        )
        pending_prefix = ""
    return out


def words_to_text(words: Iterable[WordTimestamp]) -> str:
    return " ".join(w.word for w in words).strip()


class Transcriber(Protocol):
    def transcribe(
        self, media_path: str | Path, initial_prompt: str | None = None
    ) -> list[WordTimestamp]: ...


class WhisperTranscriber:
    """Thin, thread-safe faster-whisper wrapper. The model loads lazily on first use."""

    def __init__(
        self,
        model: str = "small.en",
        device: str = "cpu",
        compute_type: str = "int8",
        beam_size: int = 5,
        cpu_threads: int = 0,
    ) -> None:
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.cpu_threads = cpu_threads
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise RuntimeError(
                    "faster-whisper is not installed. Install the server extra: "
                    "`pip install 'vodcut[server,whisper]'`."
                ) from exc
            device = self.device
            if device == "auto":
                try:
                    import ctranslate2

                    device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
                except Exception:
                    device = "cpu"
            self._model = WhisperModel(
                self.model_name,
                device=device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
            )
        return self._model

    def transcribe(
        self, media_path: str | Path, initial_prompt: str | None = None
    ) -> list[WordTimestamp]:
        with self._lock:
            model = self._load()
            segments, _info = model.transcribe(
                str(media_path),
                word_timestamps=True,
                vad_filter=True,
                beam_size=self.beam_size,
                initial_prompt=initial_prompt or None,
                condition_on_previous_text=False,
            )
            raw: list[WordTimestamp] = []
            for seg in segments:
                for w in seg.words or []:
                    raw.append(
                        WordTimestamp(
                            word=w.word,
                            start=float(w.start),
                            end=float(w.end),
                            prob=float(getattr(w, "probability", 1.0)),
                        )
                    )
        return clean_words(raw)
