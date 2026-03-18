"""Tests for the MemoryManager — integration tests with mocked OpenAI calls.

These tests mock the OpenAI API (embedding + extraction) but use a REAL Redis
instance. This gives us confidence the orchestration logic works end-to-end
without needing an OpenAI API key.
"""

from __future__ import annotations

import contextlib
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import redis.asyncio as aioredis

from memsory.engine.manager import MemoryManager
from memsory.models.config import MemsoryConfig
from memsory.models.memory import Memory

# ── Helpers ──────────────────────────────────────────────────────

def _fake_embedding(dim: int = 8) -> list[float]:
    """Generate a deterministic fake embedding."""
    return [0.1] * dim


def _fake_embedding_different(dim: int = 8) -> list[float]:
    """A different fake embedding (orthogonal-ish)."""
    return [0.9] * dim


def _mock_openai_embedding(dim: int = 8):
    """Create a mock that replaces AsyncOpenAI().embeddings.create."""
    mock_response = MagicMock()
    mock_item = MagicMock()
    mock_item.embedding = _fake_embedding(dim)
    mock_item.index = 0
    mock_response.data = [mock_item]

    embed_mock = AsyncMock(return_value=mock_response)
    return embed_mock


def _mock_openai_extraction(memories: list[dict]):
    """Create a mock that replaces AsyncOpenAI().chat.completions.create."""
    mock_response = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = json.dumps(memories)
    mock_response.choices = [mock_choice]

    chat_mock = AsyncMock(return_value=mock_response)
    return chat_mock


# ── Fixtures ─────────────────────────────────────────────────────

@pytest.fixture
def config() -> MemsoryConfig:
    return MemsoryConfig(
        redis_url="redis://localhost:6379",
        redis_key_prefix="memsory_mgr_test",
        openai_api_key="test-key-not-real",
        embedding_dimensions=8,
        similarity_threshold=0.85,
    )


@pytest.fixture
async def redis_client(config: MemsoryConfig) -> aioredis.Redis:  # type: ignore[type-arg]
    client: aioredis.Redis = aioredis.from_url(config.redis_url, decode_responses=False)  # type: ignore[type-arg]

    yield client  # type: ignore[misc]

    # Cleanup
    cursor = 0
    while True:
        cursor, keys = await client.scan(cursor=cursor, match=f"{config.redis_key_prefix}:*", count=500)
        if keys:
            await client.delete(*keys)
        if cursor == 0:
            break
    with contextlib.suppress(aioredis.ResponseError):
        await client.ft(f"{config.redis_key_prefix}_vector_idx").dropindex(delete_documents=True)
    await client.aclose()


@pytest.fixture
async def manager(config: MemsoryConfig, redis_client: aioredis.Redis) -> MemoryManager:  # type: ignore[type-arg]
    mgr = MemoryManager(config, redis_client)
    await mgr.initialize()
    return mgr


# ── Tests ────────────────────────────────────────────────────────

class TestAddMemories:
    """Test the add_memories flow (extract → embed → dedup → store)."""

    @pytest.mark.asyncio
    async def test_add_new_memories(self, manager: MemoryManager) -> None:
        """Adding text should extract and store memories."""
        extraction_data = [
            {"content": "User is a Python developer", "type": "fact", "category": "profession"},
            {"content": "User prefers dark mode", "type": "preference", "category": "technical"},
        ]

        with (
            patch.object(manager._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
            patch.object(manager._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
        ):
            results = await manager.add_memories("alice", "I'm a Python dev and I prefer dark mode")

        assert len(results) == 2
        assert all(isinstance(m, Memory) for m in results)
        assert results[0].user_id == "alice"

    @pytest.mark.asyncio
    async def test_add_empty_extraction(self, manager: MemoryManager) -> None:
        """If GPT extracts nothing, return empty list."""
        with patch.object(
            manager._extractor._client.chat.completions, "create",
            _mock_openai_extraction([]),
        ):
            results = await manager.add_memories("alice", "Hello there!")

        assert results == []

    @pytest.mark.asyncio
    async def test_dedup_by_content_hash(self, manager: MemoryManager) -> None:
        """Adding the same content twice should reinforce, not duplicate."""
        extraction_data = [
            {"content": "User is a Python developer", "type": "fact", "category": "profession"},
        ]

        with (
            patch.object(manager._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
            patch.object(manager._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
        ):
            first = await manager.add_memories("alice", "I'm a Python dev")
            second = await manager.add_memories("alice", "I'm a Python dev")

        assert len(first) == 1
        assert len(second) == 1
        # Second call should reinforce, so points should increase
        assert second[0].points > first[0].points
        assert second[0].reinforcement_count == 1


class TestRecall:
    """Test the recall flow (embed query → vector search → score → rank)."""

    @pytest.mark.asyncio
    async def test_recall_stored_memories(self, manager: MemoryManager) -> None:
        """Should find memories that were previously stored."""
        extraction_data = [
            {"content": "User is a Python developer", "type": "fact", "category": "profession"},
        ]

        with (
            patch.object(manager._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
            patch.object(manager._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
        ):
            await manager.add_memories("alice", "I'm a Python dev")
            results = await manager.recall("alice", "what does the user do?")

        assert len(results) >= 1
        assert results[0].memory.content == "User is a Python developer"
        assert results[0].final_score > 0

    @pytest.mark.asyncio
    async def test_recall_no_memories(self, manager: MemoryManager) -> None:
        """Recall on empty user should return empty."""
        with patch.object(
            manager._embedder._client.embeddings, "create",
            _mock_openai_embedding(8),
        ):
            results = await manager.recall("nobody", "anything")

        assert results == []

    @pytest.mark.asyncio
    async def test_recall_respects_top_k(self, manager: MemoryManager) -> None:
        """Should return at most top_k results."""
        extraction_data = [
            {"content": f"User fact number {i}", "type": "fact", "category": "general"}
            for i in range(5)
        ]

        # Use slightly different embeddings for each fact to avoid dedup
        call_count = 0
        original_mock = _mock_openai_embedding(8)

        async def varying_embed(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            result = await original_mock(*args, **kwargs)
            # Vary the embedding slightly
            result.data[0].embedding = [0.1 + (call_count * 0.01)] * 8
            return result

        with (
            patch.object(manager._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
            patch.object(manager._embedder._client.embeddings, "create", side_effect=varying_embed),
        ):
            await manager.add_memories("alice", "many facts")
            results = await manager.recall("alice", "facts", top_k=2)

        assert len(results) <= 2


class TestForget:
    """Test memory deletion."""

    @pytest.mark.asyncio
    async def test_forget_single_memory(self, manager: MemoryManager) -> None:
        """Should delete a specific memory."""
        extraction_data = [
            {"content": "User is a Python developer", "type": "fact", "category": "profession"},
        ]

        with (
            patch.object(manager._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
            patch.object(manager._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
        ):
            added = await manager.add_memories("alice", "Python dev")

        memory_id = added[0].id
        deleted = await manager.forget("alice", memory_id)
        assert deleted is True

        # Should not be recallable anymore
        with patch.object(
            manager._embedder._client.embeddings, "create",
            _mock_openai_embedding(8),
        ):
            results = await manager.recall("alice", "python")

        assert all(r.memory.id != memory_id for r in results)

    @pytest.mark.asyncio
    async def test_forget_nonexistent(self, manager: MemoryManager) -> None:
        """Deleting a non-existent memory should return False."""
        deleted = await manager.forget("alice", "nonexistent-id")
        assert deleted is False

    @pytest.mark.asyncio
    async def test_forget_all(self, manager: MemoryManager) -> None:
        """Should wipe all memories for a user."""
        extraction_data = [
            {"content": "User is a Python developer", "type": "fact", "category": "profession"},
            {"content": "User likes dark mode", "type": "preference", "category": "technical"},
        ]

        with (
            patch.object(manager._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
            patch.object(manager._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
        ):
            await manager.add_memories("alice", "stuff about me")

        count = await manager.forget_all("alice")
        assert count >= 1


class TestUserProfile:
    """Test profile building from memories."""

    @pytest.mark.asyncio
    async def test_build_profile(self, manager: MemoryManager) -> None:
        """Should build a profile from stored memories."""
        extraction_data = [
            {"content": "User is a Python developer", "type": "fact", "category": "profession"},
            {"content": "User prefers dark mode", "type": "preference", "category": "technical"},
        ]

        with (
            patch.object(manager._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
            patch.object(manager._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
        ):
            await manager.add_memories("alice", "Python dev, dark mode")

        profile = await manager.get_user_profile("alice")

        assert profile.user_id == "alice"
        assert profile.total_memories >= 1
        assert len(profile.facts) + len(profile.preferences) >= 1

    @pytest.mark.asyncio
    async def test_empty_profile(self, manager: MemoryManager) -> None:
        """Empty user should return an empty profile."""
        profile = await manager.get_user_profile("nobody")

        assert profile.user_id == "nobody"
        assert profile.total_memories == 0
        assert profile.facts == []
        assert profile.preferences == []

    @pytest.mark.asyncio
    async def test_profile_prompt_text(self, manager: MemoryManager) -> None:
        """Profile should produce usable text for LLM prompts."""
        extraction_data = [
            {"content": "User is a backend developer", "type": "fact", "category": "profession"},
        ]

        with (
            patch.object(manager._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
            patch.object(manager._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
        ):
            await manager.add_memories("bob", "I do backend work")

        profile = await manager.get_user_profile("bob")
        text = profile.to_prompt_text()

        assert "bob" in text
        assert "backend developer" in text
