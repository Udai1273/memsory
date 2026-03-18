"""Abstract storage backend interface.

Defines the contract that any storage backend must implement.
This allows future pluggability (PostgreSQL, SQLite, etc.) while
keeping the engine code completely decoupled from storage details.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from memsory.models.memory import Memory
from memsory.models.user import UserMetadata


class StorageBackend(ABC):
    """Abstract base class for memory storage backends."""

    # ── Memory CRUD ──────────────────────────────────────────────

    @abstractmethod
    async def save_memory(self, memory: Memory) -> None:
        """Persist a memory (create or update).

        Args:
            memory: The Memory object to store.
        """

    @abstractmethod
    async def get_memory(self, memory_id: str) -> Memory | None:
        """Retrieve a single memory by ID.

        Args:
            memory_id: The unique memory identifier.

        Returns:
            The Memory object, or None if not found.
        """

    @abstractmethod
    async def get_user_memories(
        self,
        user_id: str,
        memory_type: str | None = None,
        limit: int = 100,
    ) -> list[Memory]:
        """Retrieve all memories for a user, optionally filtered by type.

        Args:
            user_id: The user identifier.
            memory_type: Optional filter by MemoryType value.
            limit: Maximum number of memories to return.

        Returns:
            List of Memory objects.
        """

    @abstractmethod
    async def delete_memory(self, memory_id: str) -> bool:
        """Delete a single memory.

        Args:
            memory_id: The memory to delete.

        Returns:
            True if deleted, False if not found.
        """

    @abstractmethod
    async def delete_user_memories(self, user_id: str) -> int:
        """Delete ALL memories for a user (GDPR-style wipe).

        Args:
            user_id: The user whose memories to delete.

        Returns:
            Number of memories deleted.
        """

    # ── User Metadata ────────────────────────────────────────────

    @abstractmethod
    async def user_memory_count(self, user_id: str) -> int:
        """Return the number of memories stored for a user."""

    @abstractmethod
    async def save_user_metadata(self, metadata: UserMetadata) -> None:
        """Persist user metadata.

        Args:
            metadata: The UserMetadata object to store.
        """

    @abstractmethod
    async def get_user_metadata(self, user_id: str) -> UserMetadata | None:
        """Retrieve user metadata.

        Args:
            user_id: The user identifier.

        Returns:
            UserMetadata or None if user not found.
        """


class VectorBackend(ABC):
    """Abstract base class for vector similarity search backends."""

    @abstractmethod
    async def create_index(self) -> None:
        """Create the vector search index (idempotent — safe to call multiple times)."""

    @abstractmethod
    async def upsert_vector(
        self,
        memory_id: str,
        embedding: list[float],
        metadata: dict[str, str],
    ) -> None:
        """Insert or update a vector in the index.

        Args:
            memory_id: Unique identifier for this vector.
            embedding: The vector (list of floats).
            metadata: Key-value metadata stored alongside the vector.
        """

    @abstractmethod
    async def search(
        self,
        query_embedding: list[float],
        user_id: str,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """Find the most similar vectors for a given query.

        Args:
            query_embedding: The query vector.
            user_id: Scope search to this user's memories only.
            top_k: Number of results to return.

        Returns:
            List of (memory_id, similarity_score) tuples, highest score first.
        """

    @abstractmethod
    async def delete_vector(self, memory_id: str) -> None:
        """Remove a vector from the index.

        Args:
            memory_id: The vector to remove.
        """


class AuditBackend(ABC):
    """Abstract base class for audit/event logging backends."""

    @abstractmethod
    async def log_event(
        self,
        event_type: str,
        user_id: str,
        data: dict[str, str],
    ) -> str:
        """Log an audit event.

        Args:
            event_type: Type of event (e.g. 'memory_created', 'memory_recalled').
            user_id: The user involved.
            data: Additional event data.

        Returns:
            The event ID.
        """

    @abstractmethod
    async def get_events(
        self,
        user_id: str | None = None,
        event_type: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, str]]:
        """Retrieve audit events, optionally filtered.

        Args:
            user_id: Filter by user (None = all users).
            event_type: Filter by event type (None = all types).
            limit: Maximum events to return.

        Returns:
            List of event dicts with at least 'event_type', 'user_id', 'timestamp' keys.
        """
