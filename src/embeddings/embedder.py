from __future__ import annotations

import os
from typing import List

from openai import OpenAI


class Embedder:
    """Wraps OpenAI text-embedding-3-small for generating dense vectors."""

    MODEL = "text-embedding-3-small"
    DIMENSIONS = 1536

    def __init__(self, api_key: str | None = None):
        self._client = OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])

    def embed(self, text: str) -> List[float]:
        response = self._client.embeddings.create(
            model=self.MODEL,
            input=text,
        )
        return response.data[0].embedding

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        response = self._client.embeddings.create(
            model=self.MODEL,
            input=texts,
        )
        # API returns items in the same order as input
        return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
