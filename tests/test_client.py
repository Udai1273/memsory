"""Tests for the MemoryClient — public SDK interface."""

from __future__ import annotations

import contextlib
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from memsory.client import MemoryClient
from memsory.models.config import MemsoryConfig
from memsory.models.memory import Memory


def _fake_embedding(dim: int = 8) -> list[float]:
    return [0.1] * dim


def _mock_openai_embedding(dim: int = 8):
    mock_response = MagicMock()
    mock_item = MagicMock()
    mock_item.embedding = _fake_embedding(dim)
    mock_item.index = 0
    mock_response.data = [mock_item]
    return AsyncMock(return_value=mock_response)


def _mock_openai_extraction(memories: list[dict]):
    mock_response = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = json.dumps(memories)
    mock_response.choices = [mock_choice]
    return AsyncMock(return_value=mock_response)


@pytest.fixture
def config() -> MemsoryConfig:
    return MemsoryConfig(
        redis_url="redis://localhost:6379",
        redis_key_prefix="memsory_client_test",
        openai_api_key="test-key",
        embedding_dimensions=8,
    )


@pytest.fixture
async def client(config: MemsoryConfig):
    c = MemoryClient(config)
    await c.connect()
    yield c

    # Cleanup — wipe test keys
    if c._redis is not None:
        cursor = 0
        while True:
            cursor, keys = await c._redis.scan(cursor=cursor, match=f"{config.redis_key_prefix}:*", count=500)
            if keys:
                await c._redis.delete(*keys)
            if cursor == 0:
                break
        with contextlib.suppress(Exception):
            await c._redis.ft(f"{config.redis_key_prefix}_vector_idx").dropindex(delete_documents=True)

    await c.close()


class TestClientLifecycle:
    """Test connect/close and context manager."""

    @pytest.mark.asyncio
    async def test_context_manager(self, config: MemsoryConfig) -> None:
        async with MemoryClient(config) as c:
            assert c._manager is not None
            assert c._redis is not None

        # After exit, should be cleaned up
        assert c._redis is None
        assert c._manager is None

    @pytest.mark.asyncio
    async def test_not_connected_raises(self, config: MemsoryConfig) -> None:
        c = MemoryClient(config)
        with pytest.raises(RuntimeError, match="not connected"):
            await c.add("alice", "hello")

    @pytest.mark.asyncio
    async def test_health_connected(self, client: MemoryClient) -> None:
        result = await client.health()
        assert result["status"] == "ok"
        assert result["redis"] == "connected"

    @pytest.mark.asyncio
    async def test_health_disconnected(self, config: MemsoryConfig) -> None:
        c = MemoryClient(config)
        result = await c.health()
        assert result["status"] == "disconnected"


class TestClientAdd:
    """Test the add/add_conversation methods."""

    @pytest.mark.asyncio
    async def test_add_text(self, client: MemoryClient) -> None:
        extraction_data = [
            {"content": "User is a Python developer", "type": "fact", "category": "profession"},
        ]

        with (
            patch.object(client._mgr._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
            patch.object(client._mgr._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
        ):
            results = await client.add("alice", "I am a Python developer")

        assert len(results) == 1
        assert isinstance(results[0], Memory)

    @pytest.mark.asyncio
    async def test_add_conversation(self, client: MemoryClient) -> None:
        extraction_data = [
            {"content": "User is learning Rust", "type": "fact", "category": "skills"},
        ]

        with (
            patch.object(client._mgr._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
            patch.object(client._mgr._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
        ):
            results = await client.add_conversation("alice", [
                {"role": "user", "content": "I've been learning Rust lately"},
                {"role": "assistant", "content": "How's it going?"},
            ])

        assert len(results) == 1


class TestClientRecall:
    """Test the recall method."""

    @pytest.mark.asyncio
    async def test_recall(self, client: MemoryClient) -> None:
        extraction_data = [
            {"content": "User is a backend developer", "type": "fact", "category": "profession"},
        ]

        with (
            patch.object(client._mgr._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
            patch.object(client._mgr._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
        ):
            await client.add("bob", "I'm a backend dev")
            results = await client.recall("bob", "what does the user do?")

        assert len(results) >= 1
        assert results[0].memory.content == "User is a backend developer"

    @pytest.mark.asyncio
    async def test_recall_empty_user(self, client: MemoryClient) -> None:
        with patch.object(client._mgr._embedder._client.embeddings, "create", _mock_openai_embedding(8)):
            results = await client.recall("nobody", "anything")
        assert results == []


class TestClientForget:
    """Test forget and forget_all."""

    @pytest.mark.asyncio
    async def test_forget_single(self, client: MemoryClient) -> None:
        extraction_data = [
            {"content": "User likes Pizza", "type": "preference", "category": "food"},
        ]

        with (
            patch.object(client._mgr._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
            patch.object(client._mgr._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
        ):
            added = await client.add("carol", "I love pizza")

        deleted = await client.forget("carol", added[0].id)
        assert deleted is True

    @pytest.mark.asyncio
    async def test_forget_all(self, client: MemoryClient) -> None:
        extraction_data = [
            {"content": "User fact 1", "type": "fact", "category": "general"},
            {"content": "User fact 2", "type": "fact", "category": "general"},
        ]

        with (
            patch.object(client._mgr._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
            patch.object(client._mgr._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
        ):
            await client.add("dave", "stuff")

        count = await client.forget_all("dave")
        assert count >= 1


class TestClientProfile:
    """Test the profile method."""

    @pytest.mark.asyncio
    async def test_profile(self, client: MemoryClient) -> None:
        extraction_data = [
            {"content": "User lives in Berlin", "type": "fact", "category": "location"},
        ]

        with (
            patch.object(client._mgr._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
            patch.object(client._mgr._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
        ):
            await client.add("eve", "I live in Berlin")

        profile = await client.profile("eve")
        assert profile.user_id == "eve"
        assert "Berlin" in profile.to_prompt_text()
