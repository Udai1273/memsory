"""Shared test fixtures for memsory tests.

Provides a real Redis connection for integration tests.
Tests require a running Redis Stack instance (redis-stack-server or Docker).
"""

from __future__ import annotations

import contextlib
import os

import pytest
import redis.asyncio as redis

from memsory.models.config import MemsoryConfig


@pytest.fixture
def config() -> MemsoryConfig:
    """Test configuration with a unique key prefix to avoid collisions."""
    return MemsoryConfig(
        redis_url=os.environ.get("REDIS_URL", "redis://localhost:6379"),
        redis_key_prefix="memsory_test",
        openai_api_key="test-key-not-used",
        embedding_dimensions=8,  # small dims for fast tests
    )


@pytest.fixture
async def redis_client(config: MemsoryConfig) -> redis.Redis:  # type: ignore[type-arg]
    """Async Redis client. Cleans up test keys after each test."""
    client: redis.Redis = redis.from_url(config.redis_url, decode_responses=False)  # type: ignore[type-arg]

    yield client  # type: ignore[misc]

    # Cleanup: delete all keys with our test prefix
    cursor = 0
    while True:
        cursor, keys = await client.scan(cursor=cursor, match=f"{config.redis_key_prefix}:*", count=500)
        if keys:
            await client.delete(*keys)
        if cursor == 0:
            break

    # Also drop the test vector index if it exists
    with contextlib.suppress(redis.ResponseError):
        await client.ft(f"{config.redis_key_prefix}_vector_idx").dropindex(delete_documents=True)

    await client.aclose()
