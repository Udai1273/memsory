"""Redis Vector store using RediSearch for similarity search.

Uses RediSearch's vector similarity search (HNSW index) to find memories
that are semantically similar to a query. Each vector is stored in a Redis
Hash alongside metadata (user_id, memory_type) for filtered search.

Key schema:
    {prefix}:vec:{memory_id} → Redis HASH with fields:
        - user_id: str
        - memory_type: str
        - content_hash: str
        - embedding: bytes (float32 blob)

Index name:
    {prefix}_vector_idx
"""

from __future__ import annotations

import struct

import redis.asyncio as redis
from redis.commands.search.field import TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from memsory.models.config import MemsoryConfig
from memsory.storage.base import VectorBackend


def _floats_to_bytes(floats: list[float]) -> bytes:
    """Convert a list of floats to a compact bytes blob (float32).

    Redis stores vectors as raw bytes. We use little-endian float32
    for compatibility with RediSearch's FLOAT32 vector type.
    """
    return struct.pack(f"<{len(floats)}f", *floats)


def _bytes_to_floats(data: bytes) -> list[float]:
    """Convert a bytes blob back to a list of floats."""
    count = len(data) // 4  # 4 bytes per float32
    return list(struct.unpack(f"<{count}f", data))


class RedisVectorStore(VectorBackend):
    """RediSearch-based vector similarity search backend.

    Creates an HNSW vector index over Redis Hashes. Supports:
    - KNN similarity search (top-k nearest neighbors)
    - Filtered search by user_id (via Tag field)
    - Upsert (insert or update) of vectors
    """

    def __init__(self, client: redis.Redis, config: MemsoryConfig) -> None:  # type: ignore[type-arg]
        self._r = client
        self._prefix = config.redis_key_prefix
        self._dimensions = config.embedding_dimensions
        self._index_name = f"{self._prefix}_vector_idx"

    def _vec_key(self, memory_id: str) -> str:
        return f"{self._prefix}:vec:{memory_id}"

    async def create_index(self) -> None:
        """Create the RediSearch vector index. Safe to call multiple times.

        Index schema:
        - user_id: TAG (for filtered queries)
        - memory_type: TAG (for filtered queries)
        - embedding: VECTOR (HNSW, cosine similarity, float32)
        """
        try:
            # Check if index already exists
            await self._r.ft(self._index_name).info()
            return  # Index exists, nothing to do
        except redis.ResponseError:
            pass  # Index doesn't exist, create it

        schema = (
            TagField("user_id"),
            TagField("memory_type"),
            TagField("content_hash"),
            VectorField(
                "embedding",
                "HNSW",
                {
                    "TYPE": "FLOAT32",
                    "DIM": self._dimensions,
                    "DISTANCE_METRIC": "COSINE",
                    # HNSW tuning params — sensible defaults
                    "M": 16,  # max outgoing edges per node
                    "EF_CONSTRUCTION": 200,  # build-time accuracy vs speed
                },
            ),
        )

        definition = IndexDefinition(
            prefix=[f"{self._prefix}:vec:"],
            index_type=IndexType.HASH,
        )

        await self._r.ft(self._index_name).create_index(
            schema,
            definition=definition,
        )

    async def upsert_vector(
        self,
        memory_id: str,
        embedding: list[float],
        metadata: dict[str, str],
    ) -> None:
        """Insert or update a vector with its metadata.

        The vector is stored as a binary blob in a Redis Hash alongside
        the metadata fields (user_id, memory_type, content_hash).
        """
        key = self._vec_key(memory_id)
        mapping: dict[str, str | bytes] = {
            **metadata,
            "embedding": _floats_to_bytes(embedding),
        }
        await self._r.hset(key, mapping=mapping)  # type: ignore[arg-type]

    async def search(
        self,
        query_embedding: list[float],
        user_id: str,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """Find the top-k most similar vectors for a user.

        Uses RediSearch KNN query with a pre-filter on user_id tag.
        Returns results sorted by similarity (highest first).

        Cosine distance in RediSearch: 0 = identical, 2 = opposite.
        We convert to similarity: similarity = 1 - (distance / 2).
        """
        # Build the query: filter by user_id, then KNN on embedding
        query_str = f"(@user_id:{{{user_id}}})=>[KNN {top_k} @embedding $query_vec AS score]"
        query = (
            Query(query_str)
            .sort_by("score")  # ascending = most similar first (smallest distance)
            .return_fields("score")
            .dialect(2)
        )

        query_bytes = _floats_to_bytes(query_embedding)
        results = await self._r.ft(self._index_name).search(
            query,
            query_params={"query_vec": query_bytes},
        )

        # Parse results: extract memory_id from key, convert distance to similarity
        matches: list[tuple[str, float]] = []
        for doc in results.docs:
            # Key format: {prefix}:vec:{memory_id}
            memory_id = doc.id.split(":")[-1]
            distance = float(doc.score)
            similarity = 1.0 - (distance / 2.0)
            matches.append((memory_id, similarity))

        return matches

    async def delete_vector(self, memory_id: str) -> None:
        """Remove a vector from the index by deleting its Hash key."""
        await self._r.delete(self._vec_key(memory_id))

    async def find_similar_by_hash(self, content_hash: str, user_id: str) -> str | None:
        """Find a vector by content hash — for exact dedup before vector similarity.

        Args:
            content_hash: The hash to search for.
            user_id: Scope to this user.

        Returns:
            The memory_id if found, None otherwise.
        """
        query_str = f"@user_id:{{{user_id}}} @content_hash:{{{content_hash}}}"
        query = Query(query_str).return_fields("content_hash").no_content().paging(0, 1).dialect(2)

        results = await self._r.ft(self._index_name).search(query)
        if results.docs:
            return results.docs[0].id.split(":")[-1]
        return None
