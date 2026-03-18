"""Time utilities and decay math for the memory scoring system."""

from __future__ import annotations

import math
from datetime import UTC, datetime


def hours_since(dt: datetime) -> float:
    """Calculate hours elapsed since a given datetime (UTC).

    Args:
        dt: A timezone-aware datetime.

    Returns:
        Hours elapsed as a float. Minimum 0.
    """
    now = datetime.now(UTC)
    delta = (now - dt).total_seconds() / 3600.0
    return max(0.0, delta)


def decay_factor(hours_elapsed: float, decay_lambda: float = 0.001) -> float:
    """Calculate exponential decay factor.

    Uses the formula: decay = e^(-λ × hours)

    With default λ=0.001:
      - After 1 hour:   ~0.999 (basically no decay)
      - After 24 hours: ~0.976
      - After 7 days:   ~0.845
      - After 30 days:  ~0.487 (half-life ~29 days)
      - After 90 days:  ~0.115

    Args:
        hours_elapsed: Hours since last reinforcement.
        decay_lambda: Decay rate constant. Higher = faster forgetting.

    Returns:
        A float between 0 and 1 representing the decay multiplier.
    """
    return math.exp(-decay_lambda * hours_elapsed)


def effective_score(
    points: int,
    last_reinforced_at: datetime,
    decay_lambda: float = 0.001,
) -> float:
    """Calculate the effective score of a memory.

    effective_score = points × decay_factor(time_since_last_reinforced)

    This is the core formula of the reputation system:
    - High points + recent reinforcement = high score
    - High points + stale = decaying score
    - Low points + very recent = moderate score (new memory gets a chance)

    Args:
        points: Raw reputation points of the memory.
        last_reinforced_at: When the memory was last reinforced/created.
        decay_lambda: Decay rate constant.

    Returns:
        The effective score as a float.
    """
    hours = hours_since(last_reinforced_at)
    return points * decay_factor(hours, decay_lambda)
