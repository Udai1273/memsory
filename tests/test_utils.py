"""Tests for utility functions (hashing, time/decay math)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from memsory.utils.hashing import content_hash
from memsory.utils.time import decay_factor, effective_score, hours_since


class TestContentHash:
    """Test content hashing for deduplication."""

    def test_deterministic(self) -> None:
        assert content_hash("hello world") == content_hash("hello world")

    def test_case_insensitive(self) -> None:
        assert content_hash("Hello World") == content_hash("hello world")

    def test_whitespace_normalized(self) -> None:
        assert content_hash("hello  world") == content_hash("hello world")
        assert content_hash("  hello world  ") == content_hash("hello world")

    def test_different_content_different_hash(self) -> None:
        assert content_hash("hello") != content_hash("world")

    def test_hash_length(self) -> None:
        h = content_hash("test")
        assert len(h) == 16  # truncated SHA-256


class TestDecayFactor:
    """Test exponential decay math."""

    def test_no_decay_at_zero_hours(self) -> None:
        assert decay_factor(0.0) == 1.0

    def test_decay_increases_with_time(self) -> None:
        d1 = decay_factor(24.0)  # 1 day
        d7 = decay_factor(168.0)  # 7 days
        d30 = decay_factor(720.0)  # 30 days

        assert d1 > d7 > d30
        assert d1 < 1.0  # Some decay happened
        assert d30 > 0.0  # Not fully decayed

    def test_custom_lambda(self) -> None:
        # Higher lambda = faster decay
        slow = decay_factor(100.0, decay_lambda=0.001)
        fast = decay_factor(100.0, decay_lambda=0.01)
        assert fast < slow


class TestEffectiveScore:
    """Test the reputation scoring formula."""

    def test_brand_new_memory(self) -> None:
        now = datetime.now(UTC)
        score = effective_score(points=3, last_reinforced_at=now)
        # Should be close to 3.0 (minimal decay)
        assert abs(score - 3.0) < 0.01

    def test_stale_memory_decays(self) -> None:
        old = datetime.now(UTC) - timedelta(days=30)
        score = effective_score(points=3, last_reinforced_at=old)
        # Should be significantly less than 3
        assert score < 2.0

    def test_high_points_beats_low_points_when_same_age(self) -> None:
        now = datetime.now(UTC)
        high = effective_score(points=10, last_reinforced_at=now)
        low = effective_score(points=3, last_reinforced_at=now)
        assert high > low

    def test_fresh_low_can_beat_stale_high(self) -> None:
        now = datetime.now(UTC)
        stale_high = effective_score(
            points=7,
            last_reinforced_at=now - timedelta(days=90),
        )
        fresh_low = effective_score(
            points=3,
            last_reinforced_at=now,
        )
        # Fresh 3 points should beat stale 7 points after 90 days
        assert fresh_low > stale_high


class TestHoursSince:
    """Test time delta calculation."""

    def test_recent_timestamp(self) -> None:
        recent = datetime.now(UTC) - timedelta(hours=2)
        h = hours_since(recent)
        assert abs(h - 2.0) < 0.1

    def test_future_timestamp_returns_zero(self) -> None:
        future = datetime.now(UTC) + timedelta(hours=5)
        assert hours_since(future) == 0.0
