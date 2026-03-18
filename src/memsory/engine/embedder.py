"""Embedding service — converts text into vector representations.

Uses OpenAI's embedding API to turn memory content and queries into
vectors that can be compared via cosine similarity in RediSearch.
"""

from __future__ import annotations

from openai import AsyncOpenAI

from memsory.models.config import MemsoryConfig


class EmbeddingService:
    """Generates vector embeddings from text using OpenAI.

    Supports single and batch embedding. Batch is more efficient —
    one API call for multiple texts instead of one per text.

    Usage:
        embedder = EmbeddingService(config)
        vector = await embedder.embed("User is a Python developer")
        vectors = await embedder.embed_batch(["text1", "text2", "text3"])
    """

    def __init__(self, config: MemsoryConfig) -> None:
        self._client = AsyncOpenAI(api_key=config.openai_api_key)
        self._model = config.embedding_model
        self._dimensions = config.embedding_dimensions

    async def embed(self, text: str) -> list[float]:
        """Embed a single text string into a vector.

        Args:
            text: The text to embed (e.g. a memory content or a search query).

        Returns:
            A list of floats (length = embedding_dimensions).
        """
        response = await self._client.embeddings.create(
            input=[text],
            model=self._model,
            dimensions=self._dimensions,
        )
        return response.data[0].embedding

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts in a single API call.

        OpenAI supports batching — sending multiple texts in one request
        is cheaper and faster than sending them one at a time.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors, one per input text (same order).
        """
        if not texts:
            return []

        response = await self._client.embeddings.create(
            input=texts,
            model=self._model,
            dimensions=self._dimensions,
        )
        # Response data is sorted by index, but let's be explicit
        sorted_data = sorted(response.data, key=lambda x: x.index)
        return [item.embedding for item in sorted_data]
