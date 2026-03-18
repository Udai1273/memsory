"""Redis JSON storage backend for structured memory and user data.

Uses RedisJSON to store Memory objects and UserMetadata as native JSON documents.
All keys are namespaced under a configurable prefix to avoid collisions.

Key schema:
    {prefix}:memory:{memory_id}     → Memory JSON document
    {prefix}:user:{user_id}         → UserMetadata JSON document
    {prefix}:user_memories:{user_id} → Redis SET of memory IDs for this user
"""

from __future__ import annotations

import redis.asyncio as redis

from memsory.models.config import MemsoryConfig
from memsory.models.memory import Memory
from memsory.models.user import UserMetadata
from memsory.storage.base import StorageBackend


class RedisStorage(StorageBackend):
    """RedisJSON-based storage backend.

    Stores Memory and UserMetadata as JSON documents in Redis.
    Maintains a per-user SET of memory IDs for efficient user-scoped queries.
    """

    def __init__(self, client: redis.Redis, config: MemsoryConfig) -> None:  # type: ignore[type-arg]
        self._r = client
        self._prefix = config.redis_key_prefix

    # ── Key helpers ──────────────────────────────────────────────

    def _memory_key(self, memory_id: str) -> str:
        return f"{self._prefix}:memory:{memory_id}"

    def _user_key(self, user_id: str) -> str:
        return f"{self._prefix}:user:{user_id}"

    def _user_memories_key(self, user_id: str) -> str:
        return f"{self._prefix}:user_memories:{user_id}"

    # ── Memory CRUD ──────────────────────────────────────────────

    async def save_memory(self, memory: Memory) -> None:
        """Store a memory as a JSON document + track it in the user's memory set."""
        key = self._memory_key(memory.id)
        data = memory.to_redis_dict()

        pipe = self._r.pipeline()
        pipe.json().set(key, "$", data)  # type: ignore[union-attr]
        pipe.sadd(self._user_memories_key(memory.user_id), memory.id)  # type: ignore[union-attr]
        await pipe.execute()

    async def get_memory(self, memory_id: str) -> Memory | None:
        """Retrieve a memory by ID from RedisJSON."""
        key = self._memory_key(memory_id)
        data = await self._r.json().get(key)
        if data is None:
            return None
        return Memory.from_redis_dict(data)

    async def get_user_memories(
        self,
        user_id: str,
        memory_type: str | None = None,
        limit: int = 100,
    ) -> list[Memory]:
        """Retrieve all memories for a user from the user's memory set."""
        memory_ids_raw = await self._r.smembers(self._user_memories_key(user_id))
        if not memory_ids_raw:
            return []

        # Decode bytes to str if needed
        memory_ids = [
            mid.decode("utf-8") if isinstance(mid, bytes) else str(mid)
            for mid in memory_ids_raw
        ]

        # Fetch all memory documents via pipeline
        pipe = self._r.pipeline()
        for mid in memory_ids:
            pipe.json().get(self._memory_key(mid))  # type: ignore[union-attr]
        results = await pipe.execute()

        memories: list[Memory] = []
        for data in results:
            if data is None:
                continue
            mem = Memory.from_redis_dict(data)
            if memory_type is not None and mem.type.value != memory_type:
                continue
            memories.append(mem)

        # Sort by creation time (newest first) and apply limit
        memories.sort(key=lambda m: m.created_at, reverse=True)
        return memories[:limit]

    async def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory document and remove it from the user's memory set."""
        key = self._memory_key(memory_id)

        # Get the memory first to find user_id for set cleanup
        data = await self._r.json().get(key)
        if data is None:
            return False

        user_id = str(data["user_id"])

        pipe = self._r.pipeline()
        pipe.json().delete(key)  # type: ignore[union-attr]
        pipe.srem(self._user_memories_key(user_id), memory_id)  # type: ignore[union-attr]
        await pipe.execute()
        return True

    async def delete_user_memories(self, user_id: str) -> int:
        """Delete ALL memories for a user — full wipe."""
        memory_ids_raw = await self._r.smembers(self._user_memories_key(user_id))
        if not memory_ids_raw:
            return 0

        memory_ids = [
            mid.decode("utf-8") if isinstance(mid, bytes) else str(mid)
            for mid in memory_ids_raw
        ]

        pipe = self._r.pipeline()
        for mid in memory_ids:
            pipe.json().delete(self._memory_key(mid))  # type: ignore[union-attr]
        pipe.delete(self._user_memories_key(user_id))  # type: ignore[union-attr]
        await pipe.execute()

        return len(memory_ids)

    async def user_memory_count(self, user_id: str) -> int:
        """Return the number of memories stored for a user."""
        return await self._r.scard(self._user_memories_key(user_id))  # type: ignore[return-value]

    # ── User Metadata ────────────────────────────────────────────

    async def save_user_metadata(self, metadata: UserMetadata) -> None:
        key = self._user_key(metadata.user_id)
        data = metadata.to_redis_dict()
        await self._r.json().set(key, "$", data)

    async def get_user_metadata(self, user_id: str) -> UserMetadata | None:
        key = self._user_key(user_id)
        data = await self._r.json().get(key)
        if data is None:
            return None
        return UserMetadata.from_redis_dict(data)

    # ── Utilities ────────────────────────────────────────────────

    async def memory_exists(self, memory_id: str) -> bool:
        """Check if a memory exists without fetching full document."""
        return bool(await self._r.exists(self._memory_key(memory_id)))
