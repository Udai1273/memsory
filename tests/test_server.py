"""Tests for the FastAPI server endpoints.

Uses FastAPI's TestClient (httpx-based) to test all API routes.
OpenAI calls are mocked; Redis is real.
"""

from __future__ import annotations

import contextlib
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from memsory.models.config import MemsoryConfig
from memsory.server.app import create_app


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
        redis_key_prefix="memsory_api_test",
        openai_api_key="test-key",
        embedding_dimensions=8,
    )


@pytest.fixture
def test_app(config: MemsoryConfig):
    """Create a FastAPI test app and clean up after tests."""
    import redis

    app = create_app(config)

    yield app

    # Cleanup Redis keys after test
    r = redis.from_url(config.redis_url, decode_responses=False)
    cursor = 0
    while True:
        cursor, keys = r.scan(cursor=cursor, match=f"{config.redis_key_prefix}:*", count=500)
        if keys:
            r.delete(*keys)
        if cursor == 0:
            break
    with contextlib.suppress(Exception):
        r.ft(f"{config.redis_key_prefix}_vector_idx").dropindex(delete_documents=True)
    r.close()


class TestHealthEndpoint:
    def test_health(self, test_app) -> None:
        with TestClient(test_app) as client:
            resp = client.get("/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "ok"


class TestAddMemoriesEndpoint:
    def test_add_memories(self, test_app) -> None:
        with TestClient(test_app) as client:
            # Patch OpenAI calls on the global _client inside the app
            from memsory.server.app import _get_client

            mc = _get_client()

            extraction_data = [
                {"content": "User is a Python developer", "type": "fact", "category": "profession"},
            ]

            with (
                patch.object(mc._mgr._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
                patch.object(mc._mgr._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
            ):
                resp = client.post(
                    "/users/alice/memories",
                    json={"text": "I am a Python developer"},
                )

            assert resp.status_code == 200
            data = resp.json()
            assert data["memories_processed"] == 1
            assert data["memories"][0]["content"] == "User is a Python developer"
            assert data["memories"][0]["type"] == "fact"

    def test_add_empty_text_validation(self, test_app) -> None:
        with TestClient(test_app) as client:
            resp = client.post(
                "/users/alice/memories",
                json={"text": ""},
            )
            assert resp.status_code == 422  # validation error

    def test_add_conversation(self, test_app) -> None:
        with TestClient(test_app) as client:
            from memsory.server.app import _get_client

            mc = _get_client()

            extraction_data = [
                {"content": "User is learning Rust", "type": "fact", "category": "skills"},
            ]

            with (
                patch.object(mc._mgr._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
                patch.object(mc._mgr._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
            ):
                resp = client.post(
                    "/users/alice/memories/conversation",
                    json={
                        "messages": [
                            {"role": "user", "content": "I've been learning Rust"},
                            {"role": "assistant", "content": "Nice!"},
                        ]
                    },
                )

            assert resp.status_code == 200
            assert resp.json()["memories_processed"] == 1


class TestRecallEndpoint:
    def test_recall(self, test_app) -> None:
        with TestClient(test_app) as client:
            from memsory.server.app import _get_client

            mc = _get_client()

            extraction_data = [
                {"content": "User is a backend developer", "type": "fact", "category": "profession"},
            ]

            with (
                patch.object(mc._mgr._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
                patch.object(mc._mgr._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
            ):
                client.post("/users/bob/memories", json={"text": "I'm a backend dev"})

                resp = client.post(
                    "/users/bob/recall",
                    json={"query": "what does the user do?"},
                )

            assert resp.status_code == 200
            data = resp.json()
            assert len(data) >= 1
            assert data[0]["memory"]["content"] == "User is a backend developer"
            assert "final_score" in data[0]

    def test_recall_empty_user(self, test_app) -> None:
        with TestClient(test_app) as client:
            from memsory.server.app import _get_client

            mc = _get_client()

            with patch.object(mc._mgr._embedder._client.embeddings, "create", _mock_openai_embedding(8)):
                resp = client.post(
                    "/users/nobody/recall",
                    json={"query": "anything"},
                )

            assert resp.status_code == 200
            assert resp.json() == []


class TestProfileEndpoint:
    def test_get_profile(self, test_app) -> None:
        with TestClient(test_app) as client:
            from memsory.server.app import _get_client

            mc = _get_client()

            extraction_data = [
                {"content": "User lives in Berlin", "type": "fact", "category": "location"},
            ]

            with (
                patch.object(mc._mgr._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
                patch.object(mc._mgr._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
            ):
                client.post("/users/carol/memories", json={"text": "I live in Berlin"})

            resp = client.get("/users/carol/profile")

            assert resp.status_code == 200
            data = resp.json()
            assert data["user_id"] == "carol"
            assert "Berlin" in data["prompt_text"]

    def test_empty_profile(self, test_app) -> None:
        with TestClient(test_app) as client:
            resp = client.get("/users/nobody/profile")
            assert resp.status_code == 200
            data = resp.json()
            assert data["total_memories"] == 0


class TestDeleteEndpoints:
    def test_delete_single_memory(self, test_app) -> None:
        with TestClient(test_app) as client:
            from memsory.server.app import _get_client

            mc = _get_client()

            extraction_data = [
                {"content": "User likes pizza", "type": "preference", "category": "food"},
            ]

            with (
                patch.object(mc._mgr._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
                patch.object(mc._mgr._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
            ):
                add_resp = client.post("/users/dave/memories", json={"text": "I love pizza"})

            memory_id = add_resp.json()["memories"][0]["id"]
            resp = client.delete(f"/users/dave/memories/{memory_id}")

            assert resp.status_code == 200
            assert resp.json()["deleted"] is True

    def test_delete_nonexistent(self, test_app) -> None:
        with TestClient(test_app) as client:
            resp = client.delete("/users/dave/memories/fake-id-123")
            assert resp.status_code == 200
            assert resp.json()["deleted"] is False

    def test_delete_all(self, test_app) -> None:
        with TestClient(test_app) as client:
            from memsory.server.app import _get_client

            mc = _get_client()

            extraction_data = [
                {"content": "User fact", "type": "fact", "category": "general"},
            ]

            with (
                patch.object(mc._mgr._extractor._client.chat.completions, "create", _mock_openai_extraction(extraction_data)),
                patch.object(mc._mgr._embedder._client.embeddings, "create", _mock_openai_embedding(8)),
            ):
                client.post("/users/eve/memories", json={"text": "some fact"})

            resp = client.delete("/users/eve/memories")

            assert resp.status_code == 200
            assert resp.json()["count"] >= 1
