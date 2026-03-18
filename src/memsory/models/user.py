"""User profile model — compiled view of a user built from their memories."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field


class UserProfile(BaseModel):
    """Aggregated profile of a user, built from their stored memories.

    This is a read-model — it's computed from memories, not stored directly.
    The system rebuilds it on demand by reading the user's memories and
    compiling them into a structured profile.
    """

    user_id: str = Field(description="Unique user identifier")

    # Compiled from memories of type FACT
    facts: list[str] = Field(
        default_factory=list,
        description="Known facts about the user (e.g. 'Backend developer', 'Lives in Berlin')",
    )

    # Compiled from memories of type PREFERENCE
    preferences: list[str] = Field(
        default_factory=list,
        description="User preferences (e.g. 'Prefers concise answers')",
    )

    # Compiled from memories of type PATTERN
    patterns: list[str] = Field(
        default_factory=list,
        description="Observed interaction patterns (e.g. 'Frequently asks about Python')",
    )

    # Metadata
    total_memories: int = Field(default=0, description="Total number of memories stored")
    first_seen: datetime | None = Field(default=None, description="When user was first seen")
    last_seen: datetime | None = Field(default=None, description="When user was last active")

    # The profile as a single text block for injecting into LLM prompts
    def to_prompt_text(self) -> str:
        """Render the profile as a text block suitable for an LLM system prompt.

        Returns:
            A formatted string summarizing what the system knows about this user.
        """
        sections: list[str] = []

        if self.facts:
            items = "\n".join(f"  - {f}" for f in self.facts)
            sections.append(f"Known facts:\n{items}")

        if self.preferences:
            items = "\n".join(f"  - {p}" for p in self.preferences)
            sections.append(f"Preferences:\n{items}")

        if self.patterns:
            items = "\n".join(f"  - {p}" for p in self.patterns)
            sections.append(f"Interaction patterns:\n{items}")

        if not sections:
            return f"No profile information available for user {self.user_id}."

        header = f"User profile for {self.user_id} ({self.total_memories} memories):"
        return header + "\n\n" + "\n\n".join(sections)


class UserMetadata(BaseModel):
    """Lightweight user metadata stored in Redis.

    Tracks basic bookkeeping — when the user was first/last seen,
    total interaction count, etc. Not the full profile.
    """

    user_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_active_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    memory_count: int = Field(default=0)
    session_count: int = Field(default=0)

    def to_redis_dict(self) -> dict[str, str | int]:
        return {
            "user_id": self.user_id,
            "created_at": self.created_at.isoformat(),
            "last_active_at": self.last_active_at.isoformat(),
            "memory_count": self.memory_count,
            "session_count": self.session_count,
        }

    @classmethod
    def from_redis_dict(cls, data: dict[str, object]) -> UserMetadata:
        return cls(
            user_id=str(data["user_id"]),
            created_at=datetime.fromisoformat(str(data["created_at"])),
            last_active_at=datetime.fromisoformat(str(data["last_active_at"])),
            memory_count=int(data.get("memory_count", 0)),  # type: ignore[arg-type]
            session_count=int(data.get("session_count", 0)),  # type: ignore[arg-type]
        )
