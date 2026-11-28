from __future__ import annotations

import json
import os
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.transcription import Transcriber, TranscriptResult
from src.extraction import AudioType, Extractor
from src.embeddings import Embedder
from src.storage import QdrantStore


app = FastAPI(
    title="Voice-to-Structured-Data Pipeline",
    version="1.0.0",
    description="Transcribe audio, extract structured data, and search across recordings.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy singletons — initialized on first request
_transcriber: Optional[Transcriber] = None
_extractor: Optional[Extractor] = None
_embedder: Optional[Embedder] = None
_store: Optional[QdrantStore] = None


def get_transcriber() -> Transcriber:
    global _transcriber
    if _transcriber is None:
        model = os.getenv("WHISPER_MODEL", "base")
        _transcriber = Transcriber(model_name=model)
    return _transcriber


def get_extractor() -> Extractor:
    global _extractor
    if _extractor is None:
        model = os.getenv("EXTRACTION_MODEL", "gpt-4o-mini")
        _extractor = Extractor(model=model)
    return _extractor


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


def get_store() -> QdrantStore:
    global _store
    if _store is None:
        host = os.getenv("QDRANT_HOST", "localhost")
        port = int(os.getenv("QDRANT_PORT", "6333"))
        _store = QdrantStore(host=host, port=port)
    return _store


# ── Request / Response models ───────────────────────────────────────────────

class TranscribeResponse(BaseModel):
    doc_id: str
    filename: str
    audio_type: str
    language: str
    duration: float
    transcript: str
    structured: dict
    summary: str


class SearchRequest(BaseModel):
    query: str
    limit: int = 5
    audio_type: Optional[str] = None


class SearchHit(BaseModel):
    doc_id: str
    score: float
    filename: str
    audio_type: str
    summary: str
    duration: float
    language: str
    structured: dict


class SearchResponse(BaseModel):
    query: str
    hits: List[SearchHit]


class RecordingItem(BaseModel):
    doc_id: str
    filename: str
    audio_type: str
    summary: str
    duration: float
    language: str
    transcript: str
    structured: dict


# ── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "recordings": get_store().count()}


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(
    file: UploadFile = File(...),
    audio_type: str = Form("meeting"),
):
    try:
        atype = AudioType(audio_type)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail=f"audio_type must be one of: {[e.value for e in AudioType]}",
        )

    audio_bytes = await file.read()
    suffix = "." + (file.filename or "audio.wav").rsplit(".", 1)[-1].lower()

    # 1. Transcribe
    transcript: TranscriptResult = get_transcriber().transcribe_bytes(audio_bytes, suffix=suffix)

    # 2. Extract structured data
    extraction = get_extractor().extract(transcript.text, atype)
    structured_dict = extraction.output.model_dump()
    summary = structured_dict.get("summary", "")

    # 3. Embed summary + transcript for retrieval
    embed_text = f"{summary}\n\n{transcript.text[:2000]}"
    vector = get_embedder().embed(embed_text)

    # 4. Store in Qdrant
    doc_id = get_store().upsert(
        filename=file.filename or "upload",
        audio_type=atype.value,
        transcript_text=transcript.text,
        summary=summary,
        structured=structured_dict,
        embedding=vector,
        duration=transcript.duration,
        language=transcript.language,
    )

    return TranscribeResponse(
        doc_id=doc_id,
        filename=file.filename or "upload",
        audio_type=atype.value,
        language=transcript.language,
        duration=transcript.duration,
        transcript=transcript.text,
        structured=structured_dict,
        summary=summary,
    )


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=422, detail="query must not be empty")

    vector = get_embedder().embed(req.query)
    results = get_store().search(
        query_vector=vector,
        limit=req.limit,
        audio_type=req.audio_type,
    )

    hits = [
        SearchHit(
            doc_id=r.id,
            score=round(r.score, 4),
            filename=r.filename,
            audio_type=r.audio_type,
            summary=r.summary,
            duration=r.duration,
            language=r.language,
            structured=r.structured,
        )
        for r in results
    ]
    return SearchResponse(query=req.query, hits=hits)


@app.get("/recordings", response_model=List[RecordingItem])
def list_recordings(audio_type: Optional[str] = None, limit: int = 50):
    results = get_store().get_all(limit=limit, audio_type=audio_type)
    return [
        RecordingItem(
            doc_id=r.id,
            filename=r.filename,
            audio_type=r.audio_type,
            summary=r.summary,
            duration=r.duration,
            language=r.language,
            transcript=r.transcript_text,
            structured=r.structured,
        )
        for r in results
    ]


@app.delete("/recordings/{doc_id}")
def delete_recording(doc_id: str):
    try:
        get_store().delete(doc_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"deleted": doc_id}


@app.get("/export/{doc_id}")
def export_recording(doc_id: str):
    results = get_store().get_all(limit=1000)
    hit = next((r for r in results if r.id == doc_id), None)
    if not hit:
        raise HTTPException(status_code=404, detail="Recording not found")
    return {
        "doc_id": hit.id,
        "filename": hit.filename,
        "audio_type": hit.audio_type,
        "language": hit.language,
        "duration": hit.duration,
        "transcript": hit.transcript_text,
        "structured": hit.structured,
        "summary": hit.summary,
    }
