"""Memory data model — the core unit of storage in memsory."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class MemoryType(StrEnum):
    """Categories of memories the system can store."""

    FACT = "fact"  # "User is a backend developer"
    PREFERENCE = "preference"  # "Prefers concise code examples"
    PATTERN = "pattern"  # "Frequently asks about Python"
    SUMMARY = "summary"  # "Discussed building a memory system..."
    EMOTION = "emotion"  # "Was frustrated with deployment"


class Memory(BaseModel):
    """A single memory unit.

    Memories are the atomic building blocks of the system. Each one represents
    a piece of knowledge about a user — a fact, preference, pattern, etc.
    Memories compete for relevance via the reputation scoring system.
    """

    # Identity
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    user_id: str = Field(description="The user this memory belongs to")

    # Content
    type: MemoryType = Field(description="Category of this memory")
    content: str = Field(description="Human-readable memory text")
    category: str = Field(
        default="general",
        description="Sub-category (e.g. 'profession', 'communication', 'interests')",
    )
    source: str = Field(
        default="extraction",
        description="How this memory was created ('extraction', 'manual', 'summary')",
    )

    # Embedding (populated after creation by the embedding service)
    embedding: list[float] = Field(default_factory=list, description="Vector embedding of content")

    # Reputation scoring
    points: int = Field(
        default=3,
        description=(
            "Reputation points. Starts at 3 (new memory bonus). "
            "+1 each time the memory is reinforced."
        ),
    )
    reinforcement_count: int = Field(
        default=0,
        description="Number of times this memory has been reinforced by repeated mentions",
    )

    # Timestamps
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_reinforced_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_accessed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    access_count: int = Field(default=0, description="How many times this memory has been recalled")

    def reinforce(self, points: int = 1) -> None:
        """Reinforce this memory — user repeated the same fact/preference.

        Args:
            points: Points to add (default 1, configurable via MemsoryConfig).
        """
        now = datetime.now(UTC)
        self.points += points
        self.reinforcement_count += 1
        self.last_reinforced_at = now
        self.updated_at = now

    def record_access(self) -> None:
        """Record that this memory was accessed (recalled by the system)."""
        self.access_count += 1
        self.last_accessed_at = datetime.now(UTC)

    def to_redis_dict(self) -> dict[str, object]:
        """Serialize to a flat dict suitable for Redis storage.

        Excludes the embedding vector (stored separately in RediSearch).
        """
        return {
            "id": self.id,
            "user_id": self.user_id,
            "type": self.type.value,
            "content": self.content,
            "category": self.category,
            "source": self.source,
            "points": self.points,
            "reinforcement_count": self.reinforcement_count,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "last_reinforced_at": self.last_reinforced_at.isoformat(),
            "last_accessed_at": self.last_accessed_at.isoformat(),
            "access_count": self.access_count,
        }

    @classmethod
    def from_redis_dict(
        cls, data: dict[str, object], embedding: list[float] | None = None,
    ) -> Memory:
        """Deserialize from a Redis dict back into a Memory object."""
        return cls(
            id=str(data["id"]),
            user_id=str(data["user_id"]),
            type=MemoryType(str(data["type"])),
            content=str(data["content"]),
            category=str(data["category"]),
            source=str(data["source"]),
            points=int(data.get("points", 3)),  # type: ignore[arg-type]
            reinforcement_count=int(data.get("reinforcement_count", 0)),  # type: ignore[arg-type]
            created_at=datetime.fromisoformat(str(data["created_at"])),
            updated_at=datetime.fromisoformat(str(data["updated_at"])),
            last_reinforced_at=datetime.fromisoformat(str(data["last_reinforced_at"])),
            last_accessed_at=datetime.fromisoformat(str(data["last_accessed_at"])),
            access_count=int(data.get("access_count", 0)),  # type: ignore[arg-type]
            embedding=embedding or [],
        )
