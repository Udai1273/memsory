"""Tests for data models (Memory, UserProfile, UserMetadata)."""

from __future__ import annotations

from memsory.models.memory import Memory, MemoryType
from memsory.models.user import UserMetadata, UserProfile


class TestMemory:
    """Test Memory model behavior."""

    def test_create_memory_defaults(self) -> None:
        mem = Memory(user_id="alice", type=MemoryType.FACT, content="Loves Python")

        assert mem.user_id == "alice"
        assert mem.type == MemoryType.FACT
        assert mem.content == "Loves Python"
        assert mem.points == 3  # new memory bonus
        assert mem.reinforcement_count == 0
        assert mem.access_count == 0
        assert mem.category == "general"
        assert mem.source == "extraction"
        assert len(mem.id) == 32  # uuid hex

    def test_reinforce_memory(self) -> None:
        mem = Memory(user_id="alice", type=MemoryType.FACT, content="Loves Python")
        original_updated = mem.updated_at

        mem.reinforce(points=1)

        assert mem.points == 4
        assert mem.reinforcement_count == 1
        assert mem.updated_at >= original_updated

    def test_reinforce_multiple_times(self) -> None:
        mem = Memory(user_id="alice", type=MemoryType.FACT, content="Loves Python")

        for _ in range(5):
            mem.reinforce(points=1)

        assert mem.points == 8  # 3 + 5
        assert mem.reinforcement_count == 5

    def test_record_access(self) -> None:
        mem = Memory(user_id="alice", type=MemoryType.FACT, content="Loves Python")

        mem.record_access()
        mem.record_access()

        assert mem.access_count == 2

    def test_to_redis_dict(self) -> None:
        mem = Memory(user_id="alice", type=MemoryType.PREFERENCE, content="Likes concise answers")
        d = mem.to_redis_dict()

        assert d["user_id"] == "alice"
        assert d["type"] == "preference"
        assert d["content"] == "Likes concise answers"
        assert d["points"] == 3
        # Should NOT include embedding (stored separately)
        assert "embedding" not in d

    def test_roundtrip_redis_dict(self) -> None:
        original = Memory(
            user_id="bob",
            type=MemoryType.PATTERN,
            content="Asks about Redis often",
            category="interests",
            points=7,
            reinforcement_count=4,
        )
        d = original.to_redis_dict()
        restored = Memory.from_redis_dict(d)

        assert restored.user_id == original.user_id
        assert restored.type == original.type
        assert restored.content == original.content
        assert restored.category == original.category
        assert restored.points == original.points
        assert restored.reinforcement_count == original.reinforcement_count


class TestUserProfile:
    """Test UserProfile rendering."""

    def test_empty_profile(self) -> None:
        profile = UserProfile(user_id="alice")
        text = profile.to_prompt_text()
        assert "No profile information available" in text

    def test_full_profile_rendering(self) -> None:
        profile = UserProfile(
            user_id="alice",
            facts=["Backend developer", "Lives in Berlin"],
            preferences=["Prefers concise code examples"],
            patterns=["Frequently asks about Python"],
            total_memories=10,
        )
        text = profile.to_prompt_text()

        assert "Backend developer" in text
        assert "Lives in Berlin" in text
        assert "Prefers concise code examples" in text
        assert "Frequently asks about Python" in text
        assert "10 memories" in text


class TestUserMetadata:
    """Test UserMetadata serialization."""

    def test_roundtrip_redis_dict(self) -> None:
        meta = UserMetadata(user_id="alice", memory_count=5, session_count=3)
        d = meta.to_redis_dict()
        restored = UserMetadata.from_redis_dict(d)

        assert restored.user_id == "alice"
        assert restored.memory_count == 5
        assert restored.session_count == 3
