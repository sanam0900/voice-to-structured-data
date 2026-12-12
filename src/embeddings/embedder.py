from __future__ import annotations

import os
from typing import List

from google import genai


class Embedder:
    """Wraps Google gemini-embedding-001 for generating dense vectors."""

    MODEL = "gemini-embedding-001"
    DIMENSIONS = 3072

    def __init__(self, api_key: str | None = None):
        self._client = genai.Client(api_key=api_key or os.environ["GOOGLE_API_KEY"])

    def embed(self, text: str) -> List[float]:
        result = self._client.models.embed_content(model=self.MODEL, contents=text)
        return list(result.embeddings[0].values)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return [self.embed(t) for t in texts]
