"""Redis Streams audit log for tracking memory operations.

Every significant operation (create, recall, reinforce, delete) is logged
as an event in a Redis Stream. This provides:
- Debugging: trace what happened and when
- Analytics: understand usage patterns
- Compliance: audit trail for data access

Key schema:
    {prefix}:audit:{user_id}  → per-user event stream
    {prefix}:audit:global      → global event stream (all users)
"""

from __future__ import annotations

from datetime import UTC, datetime

import redis.asyncio as redis

from memsory.models.config import MemsoryConfig
from memsory.storage.base import AuditBackend


class RedisAuditLog(AuditBackend):
    """Redis Streams-based audit logging.

    Writes events to both a per-user stream and a global stream.
    Events are automatically timestamped by Redis (stream entry ID).
    """

    def __init__(self, client: redis.Redis, config: MemsoryConfig) -> None:  # type: ignore[type-arg]
        self._r = client
        self._prefix = config.redis_key_prefix
        self._max_len = config.stream_max_len

    def _user_stream_key(self, user_id: str) -> str:
        return f"{self._prefix}:audit:{user_id}"

    def _global_stream_key(self) -> str:
        return f"{self._prefix}:audit:global"

    async def log_event(
        self,
        event_type: str,
        user_id: str,
        data: dict[str, str],
    ) -> str:
        """Log an event to both the user's stream and the global stream.

        Args:
            event_type: e.g. 'memory_created', 'memory_recalled', 'memory_reinforced',
                        'memory_deleted', 'user_wiped'
            user_id: The user involved.
            data: Additional event data (memory_id, content preview, etc.)

        Returns:
            The Redis stream entry ID.
        """
        entry: dict[str, str] = {
            "event_type": event_type,
            "user_id": user_id,
            "timestamp": datetime.now(UTC).isoformat(),
            **data,
        }

        # Write to both streams in a pipeline
        # MAXLEN ~ N = approximate trimming (keeps stream at ~N entries, auto-deletes oldest)
        # The ~ means "approximately" — Redis may keep a few extra entries for efficiency
        # instead of checking exact count on every write
        maxlen = self._max_len if self._max_len > 0 else None
        pipe = self._r.pipeline()
        pipe.xadd(self._user_stream_key(user_id), entry, maxlen=maxlen, approximate=True)  # type: ignore[union-attr]
        pipe.xadd(self._global_stream_key(), entry, maxlen=maxlen, approximate=True)  # type: ignore[union-attr]
        results = await pipe.execute()

        # Return the entry ID from the user stream
        entry_id = results[0]
        if isinstance(entry_id, bytes):
            return entry_id.decode("utf-8")
        return str(entry_id)

    async def get_events(
        self,
        user_id: str | None = None,
        event_type: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, str]]:
        """Retrieve audit events from a stream.

        Args:
            user_id: If set, read from user's stream. If None, read global stream.
            event_type: Optional filter — only return events of this type.
            limit: Max events to return (most recent first).

        Returns:
            List of event dicts, newest first.
        """
        stream_key = (
            self._user_stream_key(user_id) if user_id else self._global_stream_key()
        )

        # XREVRANGE returns newest first
        raw_events = await self._r.xrevrange(stream_key, count=limit)

        events: list[dict[str, str]] = []
        for entry_id, fields in raw_events:
            # Decode bytes if needed
            event: dict[str, str] = {}
            for k, v in fields.items():
                key = k.decode("utf-8") if isinstance(k, bytes) else str(k)
                val = v.decode("utf-8") if isinstance(v, bytes) else str(v)
                event[key] = val

            eid = entry_id.decode("utf-8") if isinstance(entry_id, bytes) else str(entry_id)
            event["entry_id"] = eid

            # Apply event_type filter if specified
            if event_type is not None and event.get("event_type") != event_type:
                continue

            events.append(event)

        return events

    async def get_user_event_count(self, user_id: str) -> int:
        """Count total events in a user's audit stream."""
        stream_key = self._user_stream_key(user_id)
        return await self._r.xlen(stream_key)
