"""Decay service — manages memory importance over time.

Memories that aren't reinforced gradually lose their effective score.
This service provides utilities for batch decay calculations and
identifying memories that have decayed below a threshold (candidates
for cleanup).

The actual decay math lives in utils/time.py. This service applies
it across a user's memory collection.
"""

from __future__ import annotations

from memsory.models.config import MemsoryConfig
from memsory.models.memory import Memory
from memsory.utils.time import effective_score


class DecayService:
    """Computes and applies decay to memories.

    Decay is passive — we don't modify memories on a schedule.
    Instead, we compute effective_score on-the-fly whenever we
    need to rank or filter memories. This is simpler and avoids
    background jobs.

    This service provides batch operations for:
    - Calculating effective scores for all memories
    - Finding "faded" memories below a threshold (for cleanup)
    - Getting a decay report (debugging/analytics)
    """

    def __init__(self, config: MemsoryConfig) -> None:
        self._decay_lambda = config.decay_lambda

    def compute_effective_score(self, memory: Memory) -> float:
        """Calculate the current effective score of a memory.

        effective_score = points × e^(-λ × hours_since_reinforced)
        """
        return effective_score(
            memory.points,
            memory.last_reinforced_at,
            self._decay_lambda,
        )

    def find_faded_memories(
        self,
        memories: list[Memory],
        threshold: float = 0.5,
    ) -> list[tuple[Memory, float]]:
        """Find memories whose effective score has dropped below a threshold.

        These are candidates for cleanup — old, unreinforced memories
        that are barely contributing to the user's profile.

        Args:
            memories: List of memories to check.
            threshold: Minimum effective score to keep. Memories below
                       this are returned as "faded."

        Returns:
            List of (Memory, effective_score) tuples for faded memories,
            sorted by score ascending (most faded first).
        """
        faded: list[tuple[Memory, float]] = []
        for mem in memories:
            score = self.compute_effective_score(mem)
            if score < threshold:
                faded.append((mem, score))

        faded.sort(key=lambda x: x[1])
        return faded

    def decay_report(self, memories: list[Memory]) -> list[dict[str, object]]:
        """Generate a decay report for a set of memories.

        Useful for debugging and understanding how memories are aging.

        Returns:
            List of dicts with memory info and effective scores,
            sorted by effective score descending.
        """
        report: list[dict[str, object]] = []
        for mem in memories:
            score = self.compute_effective_score(mem)
            report.append({
                "id": mem.id,
                "content": mem.content,
                "type": mem.type.value,
                "points": mem.points,
                "reinforcement_count": mem.reinforcement_count,
                "effective_score": round(score, 3),
                "last_reinforced_at": mem.last_reinforced_at.isoformat(),
            })

        report.sort(key=lambda x: x["effective_score"], reverse=True)  # type: ignore[arg-type]
        return report
