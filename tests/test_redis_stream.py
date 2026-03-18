"""Tests for RedisAuditLog (Redis Streams event logging)."""

from __future__ import annotations

import pytest
import redis.asyncio as redis

from memsory.models.config import MemsoryConfig
from memsory.storage.redis_stream import RedisAuditLog


@pytest.fixture
def audit_log(redis_client: redis.Redis, config: MemsoryConfig) -> RedisAuditLog:  # type: ignore[type-arg]
    return RedisAuditLog(client=redis_client, config=config)


class TestAuditLogging:
    """Test event logging and retrieval."""

    async def test_log_and_get_event(self, audit_log: RedisAuditLog) -> None:
        entry_id = await audit_log.log_event(
            event_type="memory_created",
            user_id="alice",
            data={"memory_id": "mem_123", "content": "User is a developer"},
        )

        assert entry_id  # Should be a non-empty string like "1234567890-0"

        events = await audit_log.get_events(user_id="alice")
        assert len(events) == 1
        assert events[0]["event_type"] == "memory_created"
        assert events[0]["user_id"] == "alice"
        assert events[0]["memory_id"] == "mem_123"

    async def test_multiple_events_ordered_newest_first(self, audit_log: RedisAuditLog) -> None:
        await audit_log.log_event("memory_created", "alice", {"memory_id": "mem_1"})
        await audit_log.log_event("memory_recalled", "alice", {"memory_id": "mem_1"})
        await audit_log.log_event("memory_reinforced", "alice", {"memory_id": "mem_1"})

        events = await audit_log.get_events(user_id="alice")
        assert len(events) == 3
        # Newest first
        assert events[0]["event_type"] == "memory_reinforced"
        assert events[2]["event_type"] == "memory_created"

    async def test_filter_by_event_type(self, audit_log: RedisAuditLog) -> None:
        await audit_log.log_event("memory_created", "alice", {"memory_id": "mem_1"})
        await audit_log.log_event("memory_recalled", "alice", {"memory_id": "mem_1"})
        await audit_log.log_event("memory_created", "alice", {"memory_id": "mem_2"})

        created_events = await audit_log.get_events(user_id="alice", event_type="memory_created")
        assert len(created_events) == 2
        assert all(e["event_type"] == "memory_created" for e in created_events)

    async def test_global_stream_contains_all_users(self, audit_log: RedisAuditLog) -> None:
        await audit_log.log_event("memory_created", "alice", {"memory_id": "a1"})
        await audit_log.log_event("memory_created", "bob", {"memory_id": "b1"})

        # User-specific streams
        alice_events = await audit_log.get_events(user_id="alice")
        assert len(alice_events) == 1

        bob_events = await audit_log.get_events(user_id="bob")
        assert len(bob_events) == 1

        # Global stream has both
        global_events = await audit_log.get_events(user_id=None)
        assert len(global_events) == 2

    async def test_event_count(self, audit_log: RedisAuditLog) -> None:
        assert await audit_log.get_user_event_count("alice") == 0

        await audit_log.log_event("memory_created", "alice", {"memory_id": "a1"})
        await audit_log.log_event("memory_recalled", "alice", {"memory_id": "a1"})

        assert await audit_log.get_user_event_count("alice") == 2

    async def test_limit_events(self, audit_log: RedisAuditLog) -> None:
        for i in range(10):
            await audit_log.log_event("memory_created", "alice", {"memory_id": f"mem_{i}"})

        events = await audit_log.get_events(user_id="alice", limit=3)
        assert len(events) == 3
