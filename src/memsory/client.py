"""MemoryClient — the main public interface for memsory.

This is what users import and interact with. It wraps the internal
MemoryManager with a clean, simple API and handles setup/teardown
of the Redis connection and vector index.

Usage:
    from memsory import MemoryClient, MemsoryConfig

    config = MemsoryConfig(openai_api_key="sk-...")

    async with MemoryClient(config) as client:
        await client.add("alice", "I'm a Python developer in Berlin")
        memories = await client.recall("alice", "what does the user do?")
        profile = await client.profile("alice")
        print(profile.to_prompt_text())
"""

from __future__ import annotations

import logging
import random
from types import TracebackType

import redis.asyncio as aioredis

from memsory.engine.manager import MemoryManager
from memsory.engine.scorer import ScoredMemory
from memsory.models.config import MemsoryConfig
from memsory.models.memory import Memory
from memsory.models.user import UserProfile

logger = logging.getLogger("memsory.client")


class MemoryClient:
    """Main entry point for the memsory library.

    Manages the Redis connection lifecycle and exposes a simple API
    for adding, recalling, and managing memories.

    Can be used as an async context manager (recommended) or
    manually with connect()/close().
    """

    def __init__(self, config: MemsoryConfig | None = None) -> None:
        self._config = config or MemsoryConfig()
        self._redis: aioredis.Redis | None = None  # type: ignore[type-arg]
        self._manager: MemoryManager | None = None

    # ── Lifecycle ────────────────────────────────────────────────

    async def connect(self) -> None:
        """Connect to Redis and initialize the vector index.

        Called automatically when using `async with MemoryClient(...)`.
        Call manually if not using the context manager.
        """
        self._redis = aioredis.from_url(
            self._config.redis_url,
            decode_responses=False,
        )
        self._manager = MemoryManager(self._config, self._redis)
        await self._manager.initialize()
        logger.info("Connected to Redis at %s", self._config.redis_url)

    async def close(self) -> None:
        """Close the Redis connection.

        Called automatically when exiting `async with MemoryClient(...)`.
        """
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None
            self._manager = None
            logger.info("Disconnected from Redis")

    async def __aenter__(self) -> MemoryClient:
        await self.connect()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.close()

    @property
    def _mgr(self) -> MemoryManager:
        """Get the manager, raising if not connected."""
        if self._manager is None:
            msg = (
                "MemoryClient is not connected. Use `async with MemoryClient(config)`"
                " or call `await client.connect()` first."
            )
            raise RuntimeError(msg)
        return self._manager

    # ── Public API ───────────────────────────────────────────────

    async def add(self, user_id: str, text: str) -> list[Memory]:
        """Learn about a user from text.

        Extracts structured memories from the text, deduplicates against
        existing memories, and stores new ones (or reinforces existing ones).

        Args:
            user_id: The user this text is about.
            text: Any text containing user information — a message,
                  conversation snippet, bio, etc.

        Returns:
            List of Memory objects that were created or reinforced.

        Example:
            memories = await client.add("alice", "I love Python and live in Berlin")
        """
        return await self._mgr.add_memories(user_id, text)

    async def add_conversation(
        self,
        user_id: str,
        messages: list[dict[str, str]],
    ) -> list[Memory]:
        """Learn about a user from a conversation history.

        Args:
            user_id: The user this conversation is about.
            messages: List of message dicts with "role" and "content" keys.

        Returns:
            List of Memory objects created or reinforced.

        Example:
            memories = await client.add_conversation("alice", [
                {"role": "user", "content": "I've been coding in Rust lately"},
                {"role": "assistant", "content": "Nice! What are you building?"},
                {"role": "user", "content": "A CLI tool for my team"},
            ])
        """
        return await self._mgr.add_memories_from_conversation(user_id, messages)

    async def recall(
        self,
        user_id: str,
        query: str,
        top_k: int | None = None,
    ) -> list[ScoredMemory]:
        """Recall relevant memories about a user.

        Searches for memories semantically similar to the query, then
        ranks them using similarity + reputation + recency.

        Args:
            user_id: The user to recall memories for.
            query: What you want to know (e.g. "what programming language?")
            top_k: Max results to return (default: 5 from config).

        Returns:
            Ranked list of ScoredMemory objects.

        Example:
            results = await client.recall("alice", "what does the user do?")
            for r in results:
                print(f"{r.memory.content} (score: {r.final_score:.2f})")
        """
        return await self._mgr.recall(user_id, query, top_k=top_k)

    async def profile(self, user_id: str) -> UserProfile:
        """Get a compiled profile for a user.

        Aggregates all memories into a structured profile with facts,
        preferences, and patterns. Use `.to_prompt_text()` on the result
        to get text suitable for injecting into an LLM system prompt.

        Args:
            user_id: The user to build a profile for.

        Returns:
            UserProfile with facts, preferences, patterns, and metadata.

        Example:
            profile = await client.profile("alice")
            system_prompt = f"You are a helpful assistant.\\n\\n{profile.to_prompt_text()}"
        """
        return await self._mgr.get_user_profile(user_id)

    async def forget(self, user_id: str, memory_id: str) -> bool:
        """Delete a specific memory.

        Args:
            user_id: The user who owns the memory.
            memory_id: The memory to delete.

        Returns:
            True if deleted, False if not found.
        """
        return await self._mgr.forget(user_id, memory_id)

    async def forget_all(self, user_id: str) -> int:
        """Delete ALL memories for a user (GDPR-style wipe).

        Args:
            user_id: The user whose memories to wipe.

        Returns:
            Number of memories deleted.
        """
        return await self._mgr.forget_all(user_id)

    async def health(self) -> dict[str, object]:
        """Check if the system is healthy (Redis reachable).

        Returns:
            Dict with status info.
        """
        _moods = [
            "happy to be of service",
            "quietly confident",
            "remembering things so you don't have to",
            "fully caffeinated",
            "just a little vector store with big dreams",
            "doing its best",
            "living in the moment (and also in Redis)",
        ]
        mood = random.choice(_moods)
        if self._redis is None:
            return {"status": "disconnected", "mood": "a bit lonely, honestly"}
        try:
            await self._redis.ping()
            return {"status": "ok", "redis": "connected", "mood": mood}
        except Exception as e:
            return {"status": "error", "redis": str(e), "mood": "not great, not gonna lie"}
