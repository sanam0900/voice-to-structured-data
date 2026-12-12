from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import whisper


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass
class TranscriptResult:
    text: str
    segments: List[TranscriptSegment]
    language: str
    duration: float
    model_name: str

    @property
    def word_count(self) -> int:
        return len(self.text.split())


class Transcriber:
    """Wraps OpenAI Whisper for audio transcription with timestamps."""

    _SUPPORTED_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".mp4", ".mov", ".mkv"}

    def __init__(self, model_name: str = "base"):
        self.model_name = model_name
        self._model: Optional[whisper.Whisper] = None

    def _load(self) -> whisper.Whisper:
        if self._model is None:
            self._model = whisper.load_model(self.model_name)
        return self._model

    def transcribe(self, audio_path: str | Path) -> TranscriptResult:
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if path.suffix.lower() not in self._SUPPORTED_EXTS:
            raise ValueError(
                f"Unsupported audio format '{path.suffix}'. "
                f"Supported: {sorted(self._SUPPORTED_EXTS)}"
            )

        model = self._load()
        result = model.transcribe(str(path), verbose=False)

        segments = [
            TranscriptSegment(
                start=s["start"],
                end=s["end"],
                text=s["text"].strip(),
            )
            for s in result.get("segments", [])
        ]

        # Whisper doesn't expose duration directly; derive from last segment end
        duration = segments[-1].end if segments else 0.0

        return TranscriptResult(
            text=result["text"].strip(),
            segments=segments,
            language=result.get("language", "en"),
            duration=duration,
            model_name=self.model_name,
        )

    def transcribe_bytes(self, audio_bytes: bytes, suffix: str = ".wav") -> TranscriptResult:
        """Transcribe raw audio bytes (e.g. from an HTTP upload)."""
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        try:
            return self.transcribe(tmp_path)
        finally:
            os.unlink(tmp_path)
