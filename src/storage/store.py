from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels


COLLECTION_NAME = "recordings"
VECTOR_SIZE = 3072  # gemini-embedding-001


@dataclass
class SearchResult:
    id: str
    score: float
    filename: str
    audio_type: str
    transcript_text: str
    summary: str
    structured: Dict[str, Any]
    duration: float
    language: str


class QdrantStore:
    """Vector store for audio recording results (in-memory or remote)."""

    def __init__(self, host: str = "localhost", port: int = 6333):
        try:
            self._client = QdrantClient(host=host, port=port, timeout=2)
            self._client.get_collections()  # probe connection
        except Exception:
            self._client = QdrantClient(":memory:")
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = [c.name for c in self._client.get_collections().collections]
        if COLLECTION_NAME not in existing:
            self._client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=qmodels.VectorParams(
                    size=VECTOR_SIZE,
                    distance=qmodels.Distance.COSINE,
                ),
            )

    def upsert(
        self,
        *,
        filename: str,
        audio_type: str,
        transcript_text: str,
        summary: str,
        structured: Dict[str, Any],
        embedding: List[float],
        duration: float,
        language: str,
        doc_id: Optional[str] = None,
    ) -> str:
        doc_id = doc_id or str(uuid.uuid4())
        self._client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                qmodels.PointStruct(
                    id=doc_id,
                    vector=embedding,
                    payload={
                        "filename": filename,
                        "audio_type": audio_type,
                        "transcript_text": transcript_text,
                        "summary": summary,
                        "structured": structured,
                        "duration": duration,
                        "language": language,
                    },
                )
            ],
        )
        return doc_id

    def search(
        self,
        query_vector: List[float],
        limit: int = 5,
        audio_type: Optional[str] = None,
    ) -> List[SearchResult]:
        query_filter = None
        if audio_type:
            query_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="audio_type",
                        match=qmodels.MatchValue(value=audio_type),
                    )
                ]
            )

        hits = self._client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_vector,
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )

        return [
            SearchResult(
                id=str(h.id),
                score=h.score,
                filename=h.payload["filename"],
                audio_type=h.payload["audio_type"],
                transcript_text=h.payload["transcript_text"],
                summary=h.payload["summary"],
                structured=h.payload.get("structured", {}),
                duration=h.payload.get("duration", 0.0),
                language=h.payload.get("language", "en"),
            )
            for h in hits
        ]

    def get_all(
        self,
        limit: int = 100,
        audio_type: Optional[str] = None,
    ) -> List[SearchResult]:
        scroll_filter = None
        if audio_type:
            scroll_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="audio_type",
                        match=qmodels.MatchValue(value=audio_type),
                    )
                ]
            )

        records, _ = self._client.scroll(
            collection_name=COLLECTION_NAME,
            limit=limit,
            scroll_filter=scroll_filter,
            with_payload=True,
            with_vectors=False,
        )

        return [
            SearchResult(
                id=str(r.id),
                score=1.0,
                filename=r.payload["filename"],
                audio_type=r.payload["audio_type"],
                transcript_text=r.payload["transcript_text"],
                summary=r.payload["summary"],
                structured=r.payload.get("structured", {}),
                duration=r.payload.get("duration", 0.0),
                language=r.payload.get("language", "en"),
            )
            for r in records
        ]

    def delete(self, doc_id: str) -> None:
        self._client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=qmodels.PointIdsList(points=[doc_id]),
        )

    def count(self) -> int:
        return self._client.count(collection_name=COLLECTION_NAME).count
