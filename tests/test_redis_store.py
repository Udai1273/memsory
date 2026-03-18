"""Tests for RedisStorage (RedisJSON-based memory CRUD)."""

from __future__ import annotations

import pytest
import redis.asyncio as redis

from memsory.models.config import MemsoryConfig
from memsory.models.memory import Memory, MemoryType
from memsory.models.user import UserMetadata
from memsory.storage.redis_store import RedisStorage


@pytest.fixture
def store(redis_client: redis.Redis, config: MemsoryConfig) -> RedisStorage:  # type: ignore[type-arg]
    return RedisStorage(client=redis_client, config=config)


def _make_memory(user_id: str = "alice", **kwargs: object) -> Memory:
    """Helper to create a Memory with sensible defaults for testing."""
    defaults: dict[str, object] = {
        "user_id": user_id,
        "type": MemoryType.FACT,
        "content": "User is a Python developer",
        "category": "profession",
    }
    defaults.update(kwargs)
    return Memory(**defaults)  # type: ignore[arg-type]


class TestMemoryCRUD:
    """Test basic save/get/delete of memories."""

    async def test_save_and_get_memory(self, store: RedisStorage) -> None:
        mem = _make_memory()
        await store.save_memory(mem)

        retrieved = await store.get_memory(mem.id)
        assert retrieved is not None
        assert retrieved.id == mem.id
        assert retrieved.content == "User is a Python developer"
        assert retrieved.type == MemoryType.FACT
        assert retrieved.user_id == "alice"
        assert retrieved.points == 3  # default new memory points

    async def test_get_nonexistent_memory_returns_none(self, store: RedisStorage) -> None:
        result = await store.get_memory("nonexistent-id")
        assert result is None

    async def test_save_updates_existing_memory(self, store: RedisStorage) -> None:
        mem = _make_memory()
        await store.save_memory(mem)

        # Reinforce and save again
        mem.reinforce(points=1)
        await store.save_memory(mem)

        retrieved = await store.get_memory(mem.id)
        assert retrieved is not None
        assert retrieved.points == 4  # 3 initial + 1 reinforcement
        assert retrieved.reinforcement_count == 1

    async def test_delete_memory(self, store: RedisStorage) -> None:
        mem = _make_memory()
        await store.save_memory(mem)

        deleted = await store.delete_memory(mem.id)
        assert deleted is True

        # Should be gone
        result = await store.get_memory(mem.id)
        assert result is None

    async def test_delete_nonexistent_memory_returns_false(self, store: RedisStorage) -> None:
        deleted = await store.delete_memory("ghost-id")
        assert deleted is False


class TestUserMemories:
    """Test user-scoped memory operations."""

    async def test_get_user_memories(self, store: RedisStorage) -> None:
        # Create 3 memories for alice
        for i in range(3):
            mem = _make_memory(content=f"Fact {i}")
            await store.save_memory(mem)

        # Create 1 memory for bob (should not appear)
        bob_mem = _make_memory(user_id="bob", content="Bob's fact")
        await store.save_memory(bob_mem)

        alice_memories = await store.get_user_memories("alice")
        assert len(alice_memories) == 3
        assert all(m.user_id == "alice" for m in alice_memories)

    async def test_get_user_memories_filtered_by_type(self, store: RedisStorage) -> None:
        await store.save_memory(_make_memory(type=MemoryType.FACT, content="A fact"))
        await store.save_memory(_make_memory(type=MemoryType.PREFERENCE, content="A pref"))
        await store.save_memory(_make_memory(type=MemoryType.PATTERN, content="A pattern"))

        facts = await store.get_user_memories("alice", memory_type="fact")
        assert len(facts) == 1
        assert facts[0].type == MemoryType.FACT

    async def test_get_user_memories_with_limit(self, store: RedisStorage) -> None:
        for i in range(10):
            await store.save_memory(_make_memory(content=f"Fact {i}"))

        limited = await store.get_user_memories("alice", limit=3)
        assert len(limited) == 3

    async def test_delete_user_memories(self, store: RedisStorage) -> None:
        for i in range(5):
            await store.save_memory(_make_memory(content=f"Fact {i}"))

        deleted_count = await store.delete_user_memories("alice")
        assert deleted_count == 5

        remaining = await store.get_user_memories("alice")
        assert len(remaining) == 0

    async def test_memory_count(self, store: RedisStorage) -> None:
        assert await store.user_memory_count("alice") == 0

        for i in range(3):
            await store.save_memory(_make_memory(content=f"Fact {i}"))

        assert await store.user_memory_count("alice") == 3

    async def test_memory_exists(self, store: RedisStorage) -> None:
        mem = _make_memory()
        assert await store.memory_exists(mem.id) is False

        await store.save_memory(mem)
        assert await store.memory_exists(mem.id) is True


class TestUserMetadata:
    """Test user metadata storage."""

    async def test_save_and_get_user_metadata(self, store: RedisStorage) -> None:
        meta = UserMetadata(user_id="alice", memory_count=5, session_count=2)
        await store.save_user_metadata(meta)

        retrieved = await store.get_user_metadata("alice")
        assert retrieved is not None
        assert retrieved.user_id == "alice"
        assert retrieved.memory_count == 5
        assert retrieved.session_count == 2

    async def test_get_nonexistent_user_returns_none(self, store: RedisStorage) -> None:
        result = await store.get_user_metadata("ghost")
        assert result is None
