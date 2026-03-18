"""Tests for the relevance scorer — formula correctness and ranking behavior."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from memsory.engine.scorer import RelevanceScorer, ScoredMemory
from memsory.models.config import MemsoryConfig
from memsory.models.memory import Memory, MemoryType


def _make_config() -> MemsoryConfig:
    return MemsoryConfig(openai_api_key="test-key", decay_lambda=0.001)


def _make_memory(
    content: str = "test",
    points: int = 3,
    reinforcement_count: int = 0,
    hours_ago: float = 0,
    access_hours_ago: float = 0,
) -> Memory:
    """Create a Memory with specific age and access timing."""
    now = datetime.now(UTC)
    created = now - timedelta(hours=hours_ago)
    mem = Memory(
        user_id="alice",
        type=MemoryType.FACT,
        content=content,
        points=points,
        reinforcement_count=reinforcement_count,
    )
    # Backdate timestamps for testing
    mem.created_at = created
    mem.updated_at = created
    mem.last_reinforced_at = created
    mem.last_accessed_at = now - timedelta(hours=access_hours_ago)
    return mem


class TestScoring:
    """Test the scoring formula produces expected values."""

    def test_perfect_similarity_new_memory(self) -> None:
        """A brand new memory with perfect similarity should score high."""
        scorer = RelevanceScorer(_make_config())
        mem = _make_memory(points=3, hours_ago=0)
        result = scorer.score(mem, similarity=1.0)

        assert isinstance(result, ScoredMemory)
        assert result.similarity == 1.0
        assert result.final_score > 0.8  # should be high

    def test_zero_similarity_still_gets_some_score(self) -> None:
        """Even with 0 similarity, reputation and recency contribute."""
        scorer = RelevanceScorer(_make_config())
        mem = _make_memory(points=3, hours_ago=0)
        result = scorer.score(mem, similarity=0.0)

        assert result.final_score > 0  # not zero because of rep + recency

    def test_higher_points_increases_score(self) -> None:
        """Memory with more points (reinforced more) should score higher."""
        scorer = RelevanceScorer(_make_config())
        mem_low = _make_memory(points=3)
        mem_high = _make_memory(points=15)

        result_low = scorer.score(mem_low, similarity=0.8)
        result_high = scorer.score(mem_high, similarity=0.8)

        assert result_high.final_score > result_low.final_score

    def test_old_memory_scores_lower(self) -> None:
        """An old memory should score lower due to decay."""
        scorer = RelevanceScorer(_make_config())
        mem_new = _make_memory(hours_ago=0)
        mem_old = _make_memory(hours_ago=5000)  # ~200 days old

        result_new = scorer.score(mem_new, similarity=0.8)
        result_old = scorer.score(mem_old, similarity=0.8)

        assert result_new.final_score > result_old.final_score

    def test_recently_accessed_scores_higher(self) -> None:
        """A recently accessed memory should get a recency bonus."""
        scorer = RelevanceScorer(_make_config())
        mem_recent = _make_memory(access_hours_ago=0)
        mem_stale = _make_memory(access_hours_ago=168)  # 1 week ago

        result_recent = scorer.score(mem_recent, similarity=0.8)
        result_stale = scorer.score(mem_stale, similarity=0.8)

        assert result_recent.final_score > result_stale.final_score

    def test_reputation_soft_cap(self) -> None:
        """Reputation normalization should follow the soft cap formula."""
        scorer = RelevanceScorer(_make_config())
        # A memory with 5 points, just created → effective ≈ 5
        # norm_reputation = 5 / (5 + 5) = 0.5
        mem = _make_memory(points=5, hours_ago=0)
        result = scorer.score(mem, similarity=0.5)

        # reputation should be close to 5 (no decay since hours=0)
        assert abs(result.reputation - 5.0) < 0.1

    def test_score_components_stored(self) -> None:
        """ScoredMemory should store all component values."""
        scorer = RelevanceScorer(_make_config())
        mem = _make_memory()
        result = scorer.score(mem, similarity=0.75)

        assert result.memory is mem
        assert result.similarity == 0.75
        assert result.reputation > 0
        assert result.final_score > 0


class TestRanking:
    """Test score_and_rank behavior."""

    def test_ranking_order(self) -> None:
        """Memories should be ranked by final_score descending."""
        scorer = RelevanceScorer(_make_config())
        memories = [
            (_make_memory(points=3), 0.5),   # low sim
            (_make_memory(points=10), 0.9),  # high sim + high points = best
            (_make_memory(points=3), 0.8),   # medium sim
        ]

        ranked = scorer.score_and_rank(memories)

        assert len(ranked) == 3
        assert ranked[0].final_score >= ranked[1].final_score
        assert ranked[1].final_score >= ranked[2].final_score

    def test_ranking_empty_list(self) -> None:
        scorer = RelevanceScorer(_make_config())
        assert scorer.score_and_rank([]) == []

    def test_ranking_single_item(self) -> None:
        scorer = RelevanceScorer(_make_config())
        mem = _make_memory()
        ranked = scorer.score_and_rank([(mem, 0.9)])

        assert len(ranked) == 1
        assert ranked[0].memory is mem

    def test_similarity_dominates(self) -> None:
        """With default weights (0.6 sim), similarity should have the most impact."""
        scorer = RelevanceScorer(_make_config())
        # Same points/age, different similarity
        mem_high_sim = _make_memory()
        mem_low_sim = _make_memory()

        ranked = scorer.score_and_rank([
            (mem_low_sim, 0.3),
            (mem_high_sim, 0.95),
        ])

        assert ranked[0].memory is mem_high_sim


class TestScoredMemoryRepr:
    def test_repr_format(self) -> None:
        mem = _make_memory(content="Python lover")
        scored = ScoredMemory(memory=mem, similarity=0.85, reputation=3.0, final_score=0.72)
        r = repr(scored)
        assert "0.720" in r
        assert "0.850" in r
        assert "Python lover" in r
