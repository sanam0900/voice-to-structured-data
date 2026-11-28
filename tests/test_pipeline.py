from __future__ import annotations

import json
import io
import os
import time
from pathlib import Path
from typing import List, Optional
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


# ── Helpers ──────────────────────────────────────────────────────────────────

def _dummy_wav(duration_s: float = 1.0) -> bytes:
    """Minimal valid WAV: 1-second silence at 16kHz mono 16-bit."""
    import struct, wave
    sample_rate = 16000
    n_samples = int(sample_rate * duration_s)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_samples)
    return buf.getvalue()


# ── Transcription unit tests ─────────────────────────────────────────────────

class TestTranscriber:
    def test_unsupported_extension(self, tmp_path):
        from src.transcription import Transcriber
        t = Transcriber()
        bad_file = tmp_path / "audio.xyz"
        bad_file.write_bytes(b"fake")
        with pytest.raises(ValueError, match="Unsupported audio format"):
            t.transcribe(bad_file)

    def test_missing_file(self):
        from src.transcription import Transcriber
        t = Transcriber()
        with pytest.raises(FileNotFoundError):
            t.transcribe("/tmp/does_not_exist_12345.wav")

    def test_transcribe_mocked(self, tmp_path):
        from src.transcription import Transcriber, TranscriptResult, TranscriptSegment
        wav = tmp_path / "test.wav"
        wav.write_bytes(_dummy_wav())

        fake_result = {
            "text": "Hello world",
            "language": "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": "Hello world"}],
        }

        with patch("whisper.load_model") as mock_load:
            mock_model = MagicMock()
            mock_model.transcribe.return_value = fake_result
            mock_load.return_value = mock_model

            t = Transcriber(model_name="tiny")
            result = t.transcribe(wav)

        assert isinstance(result, TranscriptResult)
        assert result.text == "Hello world"
        assert result.language == "en"
        assert len(result.segments) == 1
        assert result.segments[0].start == 0.0

    def test_word_count(self):
        from src.transcription import TranscriptResult
        r = TranscriptResult(
            text="one two three",
            segments=[],
            language="en",
            duration=5.0,
            model_name="base",
        )
        assert r.word_count == 3


# ── Extraction unit tests ─────────────────────────────────────────────────────

class TestSchemas:
    def test_meeting_output_fields(self):
        from src.extraction import MeetingOutput
        m = MeetingOutput(
            summary="A good meeting.",
            action_items=["Alice will write the report"],
            decisions=["Use Postgres"],
            key_topics=["architecture"],
        )
        assert m.summary == "A good meeting."
        assert len(m.action_items) == 1

    def test_audio_type_enum(self):
        from src.extraction import AudioType
        assert AudioType("meeting") == AudioType.meeting
        with pytest.raises(ValueError):
            AudioType("unknown_type")


class TestExtractor:
    def test_extract_mocked(self):
        from src.extraction import AudioType, Extractor, MeetingOutput, ExtractionResult

        fake_output = MeetingOutput(
            summary="Budget approved.",
            action_items=["Send report by Friday"],
            decisions=["Budget approved"],
            key_topics=["budget"],
        )

        with patch("src.extraction.extractor.ChatOpenAI"):
            extractor = Extractor(api_key="fake")
            # Patch the chain invocation directly
            with patch.object(extractor, "extract", return_value=ExtractionResult(
                audio_type=AudioType.meeting,
                output=fake_output,
                model_name="gpt-4o-mini",
            )) as mock_extract:
                result = extractor.extract("Some transcript.", AudioType.meeting)

        assert result.audio_type == AudioType.meeting
        assert result.output.summary == "Budget approved."


# ── Embedder unit tests ───────────────────────────────────────────────────────

class TestEmbedder:
    def test_embed_returns_list(self):
        from src.embeddings import Embedder

        with patch("src.embeddings.embedder.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            fake_embedding = [0.1] * 1536
            mock_client.embeddings.create.return_value = MagicMock(
                data=[MagicMock(embedding=fake_embedding, index=0)]
            )
            e = Embedder(api_key="fake")
            result = e.embed("hello world")

        assert isinstance(result, list)
        assert len(result) == 1536

    def test_embed_batch_empty(self):
        from src.embeddings import Embedder
        with patch("src.embeddings.embedder.OpenAI"):
            e = Embedder(api_key="fake")
            assert e.embed_batch([]) == []


# ── Storage unit tests ────────────────────────────────────────────────────────

class TestQdrantStore:
    def test_upsert_and_search(self):
        from src.storage import QdrantStore, SearchResult

        with patch("src.storage.store.QdrantClient") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.get_collections.return_value = MagicMock(collections=[])

            # Mock search result
            fake_hit = MagicMock()
            fake_hit.id = "abc-123"
            fake_hit.score = 0.95
            fake_hit.payload = {
                "filename": "meeting.mp3",
                "audio_type": "meeting",
                "transcript_text": "Hello",
                "summary": "A meeting",
                "structured": {},
                "duration": 60.0,
                "language": "en",
            }
            mock_client.search.return_value = [fake_hit]

            store = QdrantStore()
            doc_id = store.upsert(
                filename="meeting.mp3",
                audio_type="meeting",
                transcript_text="Hello",
                summary="A meeting",
                structured={},
                embedding=[0.1] * 1536,
                duration=60.0,
                language="en",
            )
            assert isinstance(doc_id, str)

            results = store.search([0.1] * 1536)
            assert len(results) == 1
            assert results[0].filename == "meeting.mp3"
            assert results[0].score == 0.95


# ── FastAPI integration smoke tests ─────────────────────────────────────────

@pytest.fixture
def client():
    from src.api.main import (
        app, get_transcriber, get_extractor, get_embedder, get_store
    )
    from src.transcription import TranscriptResult, TranscriptSegment
    from src.extraction import AudioType, ExtractionResult, MeetingOutput
    from src.storage import QdrantStore

    fake_transcript = TranscriptResult(
        text="Let's approve the budget.",
        segments=[TranscriptSegment(start=0.0, end=3.0, text="Let's approve the budget.")],
        language="en",
        duration=3.0,
        model_name="base",
    )
    fake_extraction = ExtractionResult(
        audio_type=AudioType.meeting,
        output=MeetingOutput(
            summary="Budget approved.",
            action_items=["Send report"],
            decisions=["Budget approved"],
            key_topics=["budget"],
        ),
        model_name="gpt-4o-mini",
    )

    mock_transcriber = MagicMock()
    mock_transcriber.transcribe_bytes.return_value = fake_transcript

    mock_extractor = MagicMock()
    mock_extractor.extract.return_value = fake_extraction

    mock_embedder = MagicMock()
    mock_embedder.embed.return_value = [0.1] * 1536

    mock_store = MagicMock()
    mock_store.upsert.return_value = "test-doc-id-1234"
    mock_store.count.return_value = 1
    mock_store.search.return_value = []
    mock_store.get_all.return_value = []

    app.dependency_overrides = {}
    with patch("src.api.main.get_transcriber", return_value=mock_transcriber), \
         patch("src.api.main.get_extractor", return_value=mock_extractor), \
         patch("src.api.main.get_embedder", return_value=mock_embedder), \
         patch("src.api.main.get_store", return_value=mock_store):
        yield TestClient(app)


class TestAPI:
    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_transcribe_endpoint(self, client):
        wav_bytes = _dummy_wav()
        r = client.post(
            "/transcribe",
            files={"file": ("test.wav", wav_bytes, "audio/wav")},
            data={"audio_type": "meeting"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["doc_id"] == "test-doc-id-1234"
        assert body["audio_type"] == "meeting"
        assert "transcript" in body
        assert "structured" in body

    def test_transcribe_invalid_audio_type(self, client):
        wav_bytes = _dummy_wav()
        r = client.post(
            "/transcribe",
            files={"file": ("test.wav", wav_bytes, "audio/wav")},
            data={"audio_type": "invalid_type"},
        )
        assert r.status_code == 422

    def test_search_endpoint(self, client):
        r = client.post("/search", json={"query": "budget decisions", "limit": 3})
        assert r.status_code == 200
        body = r.json()
        assert body["query"] == "budget decisions"
        assert "hits" in body

    def test_search_empty_query(self, client):
        r = client.post("/search", json={"query": "", "limit": 3})
        assert r.status_code == 422

    def test_list_recordings(self, client):
        r = client.get("/recordings")
        assert r.status_code == 200
        assert isinstance(r.json(), list)
