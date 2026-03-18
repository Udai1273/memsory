"""Tests for RedisVectorStore (RediSearch vector similarity search)."""

from __future__ import annotations

import asyncio

import pytest
import redis.asyncio as redis

from memsory.models.config import MemsoryConfig
from memsory.storage.redis_vector import RedisVectorStore, _bytes_to_floats, _floats_to_bytes


@pytest.fixture
async def vector_store(redis_client: redis.Redis, config: MemsoryConfig) -> RedisVectorStore:  # type: ignore[type-arg]
    store = RedisVectorStore(client=redis_client, config=config)
    await store.create_index()
    # Small delay for index to be ready
    await asyncio.sleep(0.1)
    return store


def _fake_embedding(dim: int = 8, seed: float = 1.0) -> list[float]:
    """Generate a deterministic fake embedding vector."""
    return [seed * (i + 1) / dim for i in range(dim)]


class TestByteConversion:
    """Test float <-> bytes conversion utilities."""

    def test_roundtrip(self) -> None:
        original = [0.1, 0.2, 0.3, -0.5, 1.0]
        converted = _bytes_to_floats(_floats_to_bytes(original))
        for a, b in zip(original, converted, strict=True):
            assert abs(a - b) < 1e-6

    def test_empty_vector(self) -> None:
        assert _bytes_to_floats(_floats_to_bytes([])) == []


class TestVectorIndex:
    """Test index creation and basic vector operations."""

    async def test_create_index_idempotent(
        self, redis_client: redis.Redis, config: MemsoryConfig  # type: ignore[type-arg]
    ) -> None:
        """Creating the index twice should not raise."""
        store = RedisVectorStore(client=redis_client, config=config)
        await store.create_index()
        await store.create_index()  # Should not fail

    async def test_upsert_and_search(self, vector_store: RedisVectorStore) -> None:
        # Insert 3 vectors for alice
        for i in range(3):
            await vector_store.upsert_vector(
                memory_id=f"mem_{i}",
                embedding=_fake_embedding(seed=float(i + 1)),
                metadata={"user_id": "alice", "memory_type": "fact", "content_hash": f"hash_{i}"},
            )

        # Small delay for indexing
        await asyncio.sleep(0.2)

        # Search with a query similar to mem_0 (seed=1.0)
        query = _fake_embedding(seed=1.0)
        results = await vector_store.search(query_embedding=query, user_id="alice", top_k=3)

        assert len(results) > 0
        # First result should be mem_0 (exact match)
        memory_ids = [mid for mid, score in results]
        assert "mem_0" in memory_ids

    async def test_search_scoped_by_user(self, vector_store: RedisVectorStore) -> None:
        """Searching for alice's vectors should not return bob's."""
        await vector_store.upsert_vector(
            memory_id="alice_mem",
            embedding=_fake_embedding(seed=1.0),
            metadata={"user_id": "alice", "memory_type": "fact", "content_hash": "h1"},
        )
        await vector_store.upsert_vector(
            memory_id="bob_mem",
            embedding=_fake_embedding(seed=1.0),
            metadata={"user_id": "bob", "memory_type": "fact", "content_hash": "h2"},
        )

        await asyncio.sleep(0.2)

        results = await vector_store.search(
            query_embedding=_fake_embedding(seed=1.0),
            user_id="alice",
            top_k=5,
        )

        memory_ids = [mid for mid, _ in results]
        assert "alice_mem" in memory_ids
        assert "bob_mem" not in memory_ids

    async def test_delete_vector(self, vector_store: RedisVectorStore) -> None:
        await vector_store.upsert_vector(
            memory_id="to_delete",
            embedding=_fake_embedding(seed=1.0),
            metadata={"user_id": "alice", "memory_type": "fact", "content_hash": "h1"},
        )
        await asyncio.sleep(0.1)

        await vector_store.delete_vector("to_delete")
        await asyncio.sleep(0.1)

        results = await vector_store.search(
            query_embedding=_fake_embedding(seed=1.0),
            user_id="alice",
            top_k=5,
        )
        memory_ids = [mid for mid, _ in results]
        assert "to_delete" not in memory_ids


class TestContentHashLookup:
    """Test exact-match dedup via content hash."""

    async def test_find_by_content_hash(self, vector_store: RedisVectorStore) -> None:
        await vector_store.upsert_vector(
            memory_id="mem_abc",
            embedding=_fake_embedding(seed=1.0),
            metadata={"user_id": "alice", "memory_type": "fact", "content_hash": "deadbeef12345678"},
        )
        await asyncio.sleep(0.2)

        found = await vector_store.find_similar_by_hash("deadbeef12345678", user_id="alice")
        assert found == "mem_abc"

    async def test_find_by_content_hash_not_found(self, vector_store: RedisVectorStore) -> None:
        found = await vector_store.find_similar_by_hash("nonexistent", user_id="alice")
        assert found is None
