"""Tests for the decay service — effective score calculations and faded memory detection."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from memsory.engine.decay import DecayService
from memsory.models.config import MemsoryConfig
from memsory.models.memory import Memory, MemoryType


def _make_config(decay_lambda: float = 0.001) -> MemsoryConfig:
    return MemsoryConfig(openai_api_key="test-key", decay_lambda=decay_lambda)


def _make_memory(
    content: str = "test",
    points: int = 3,
    hours_ago: float = 0,
) -> Memory:
    now = datetime.now(UTC)
    mem = Memory(
        user_id="alice",
        type=MemoryType.FACT,
        content=content,
        points=points,
    )
    mem.created_at = now - timedelta(hours=hours_ago)
    mem.last_reinforced_at = now - timedelta(hours=hours_ago)
    return mem


class TestEffectiveScore:
    """Test compute_effective_score calculations."""

    def test_brand_new_memory(self) -> None:
        """A just-created memory should have effective_score ≈ points."""
        decay = DecayService(_make_config())
        mem = _make_memory(points=3, hours_ago=0)
        score = decay.compute_effective_score(mem)

        assert abs(score - 3.0) < 0.01  # almost no decay

    def test_decay_after_time(self) -> None:
        """Score should decrease over time."""
        decay = DecayService(_make_config(decay_lambda=0.001))
        mem = _make_memory(points=3, hours_ago=1000)  # ~42 days
        score = decay.compute_effective_score(mem)

        assert score < 3.0  # definitely decayed
        assert score > 0    # but not gone

    def test_heavy_decay(self) -> None:
        """With high lambda, decay should be aggressive."""
        decay = DecayService(_make_config(decay_lambda=0.01))
        mem = _make_memory(points=3, hours_ago=1000)
        score = decay.compute_effective_score(mem)

        assert score < 0.1  # mostly gone

    def test_high_points_resists_decay(self) -> None:
        """A heavily reinforced memory decays slower in absolute terms."""
        decay = DecayService(_make_config())
        mem_low = _make_memory(points=3, hours_ago=500)
        mem_high = _make_memory(points=20, hours_ago=500)

        score_low = decay.compute_effective_score(mem_low)
        score_high = decay.compute_effective_score(mem_high)

        # Same decay factor, but higher base → higher effective score
        assert score_high > score_low

    def test_zero_hours_no_decay(self) -> None:
        decay = DecayService(_make_config())
        mem = _make_memory(points=5, hours_ago=0)
        score = decay.compute_effective_score(mem)
        assert abs(score - 5.0) < 0.01


class TestFindFadedMemories:
    """Test memory cleanup detection."""

    def test_no_faded_memories(self) -> None:
        """Fresh memories should not be flagged as faded."""
        decay = DecayService(_make_config())
        memories = [
            _make_memory(points=3, hours_ago=0),
            _make_memory(points=5, hours_ago=10),
        ]
        faded = decay.find_faded_memories(memories, threshold=0.5)
        assert faded == []

    def test_finds_faded_memories(self) -> None:
        """Old low-point memories should be flagged."""
        decay = DecayService(_make_config(decay_lambda=0.01))
        memories = [
            _make_memory(content="fresh", points=3, hours_ago=0),
            _make_memory(content="ancient", points=1, hours_ago=5000),
        ]
        faded = decay.find_faded_memories(memories, threshold=0.5)

        assert len(faded) == 1
        assert faded[0][0].content == "ancient"
        assert faded[0][1] < 0.5  # the effective score

    def test_faded_sorted_by_score(self) -> None:
        """Results should be sorted by score ascending (most faded first)."""
        decay = DecayService(_make_config(decay_lambda=0.01))
        memories = [
            _make_memory(content="slightly_old", points=1, hours_ago=200),
            _make_memory(content="very_old", points=1, hours_ago=5000),
        ]
        faded = decay.find_faded_memories(memories, threshold=0.5)

        assert len(faded) == 2
        assert faded[0][1] <= faded[1][1]  # most faded first
        assert faded[0][0].content == "very_old"

    def test_empty_list(self) -> None:
        decay = DecayService(_make_config())
        assert decay.find_faded_memories([], threshold=0.5) == []

    def test_custom_threshold(self) -> None:
        """Higher threshold should catch more memories as 'faded'."""
        decay = DecayService(_make_config())
        memories = [_make_memory(points=3, hours_ago=500)]

        faded_low = decay.find_faded_memories(memories, threshold=0.1)
        faded_high = decay.find_faded_memories(memories, threshold=10.0)

        assert len(faded_high) >= len(faded_low)


class TestDecayReport:
    """Test the decay report generation."""

    def test_report_structure(self) -> None:
        decay = DecayService(_make_config())
        memories = [
            _make_memory(content="fact1", points=3),
            _make_memory(content="fact2", points=5),
        ]
        report = decay.decay_report(memories)

        assert len(report) == 2
        for entry in report:
            assert "id" in entry
            assert "content" in entry
            assert "type" in entry
            assert "points" in entry
            assert "effective_score" in entry
            assert "last_reinforced_at" in entry

    def test_report_sorted_by_score(self) -> None:
        """Report should be sorted by effective_score descending."""
        decay = DecayService(_make_config())
        memories = [
            _make_memory(content="low", points=1),
            _make_memory(content="high", points=10),
        ]
        report = decay.decay_report(memories)

        assert report[0]["content"] == "high"
        assert report[0]["effective_score"] >= report[1]["effective_score"]  # type: ignore[operator]

    def test_report_empty(self) -> None:
        decay = DecayService(_make_config())
        assert decay.decay_report([]) == []
