"""Relevance scorer — ranks memories by combining multiple signals.

When the system recalls memories, it gets raw results from vector search
(similarity scores). But similarity alone isn't enough — a memory that's
semantically close but stale and rarely reinforced shouldn't beat a
frequently-reinforced recent memory.

The scorer combines:
1. Vector similarity (how close is the meaning?)
2. Effective score (points × decay — is this memory trustworthy and recent?)
3. Access recency (was this memory useful recently?)

into a single final relevance score for ranking.
"""

from __future__ import annotations

from memsory.models.config import MemsoryConfig
from memsory.models.memory import Memory
from memsory.utils.time import effective_score, hours_since


class ScoredMemory:
    """A memory with its computed relevance score and breakdown."""

    def __init__(
        self,
        memory: Memory,
        similarity: float,
        reputation: float,
        final_score: float,
    ) -> None:
        self.memory = memory
        self.similarity = similarity  # 0-1, from vector search
        self.reputation = reputation  # points × decay
        self.final_score = final_score  # combined score

    def __repr__(self) -> str:
        return (
            f"ScoredMemory(score={self.final_score:.3f}, "
            f"sim={self.similarity:.3f}, rep={self.reputation:.1f}, "
            f"content={self.memory.content!r})"
        )


class RelevanceScorer:
    """Scores and ranks memories by combining similarity + reputation + recency.

    The formula:
        final_score = (w_sim × similarity) + (w_rep × norm_rep) + (w_rec × recency)

    Where:
        - similarity: cosine similarity from vector search (0 to 1)
        - normalized_reputation: effective_score / max_possible (0 to 1ish)
        - recency_bonus: bonus for recently accessed memories (0 to 1)

    Weights default to similarity-heavy because semantic relevance matters most,
    but reputation ensures repeatedly-confirmed facts rise to the top.
    """

    def __init__(
        self,
        config: MemsoryConfig,
        weight_similarity: float = 0.6,
        weight_reputation: float = 0.3,
        weight_recency: float = 0.1,
    ) -> None:
        self._decay_lambda = config.decay_lambda
        self._w_sim = weight_similarity
        self._w_rep = weight_reputation
        self._w_rec = weight_recency

    def score(self, memory: Memory, similarity: float) -> ScoredMemory:
        """Score a single memory given its vector similarity.

        Args:
            memory: The Memory object.
            similarity: Cosine similarity score from vector search (0 to 1).

        Returns:
            A ScoredMemory with the computed final score.
        """
        # 1. Reputation: points × decay
        reputation = effective_score(
            memory.points,
            memory.last_reinforced_at,
            self._decay_lambda,
        )

        # Normalize reputation to roughly 0-1 range
        # A brand-new memory has 3 points, heavily reinforced might have 20+
        # We use a soft cap: reputation / (reputation + 5)
        # This gives: 3→0.375, 5→0.5, 10→0.667, 20→0.8
        norm_reputation = reputation / (reputation + 5.0)

        # 2. Recency bonus: how recently was this memory accessed?
        # Decays over hours, similar formula to reputation decay
        hours_since_access = hours_since(memory.last_accessed_at)
        # Fast decay for access recency (24h half-life)
        recency = 1.0 / (1.0 + hours_since_access / 24.0)

        # 3. Combine
        final = (
            self._w_sim * similarity
            + self._w_rep * norm_reputation
            + self._w_rec * recency
        )

        return ScoredMemory(
            memory=memory,
            similarity=similarity,
            reputation=reputation,
            final_score=final,
        )

    def score_and_rank(
        self,
        memories_with_similarity: list[tuple[Memory, float]],
    ) -> list[ScoredMemory]:
        """Score and rank a list of memories.

        Args:
            memories_with_similarity: List of (Memory, similarity_score) tuples
                                       from vector search.

        Returns:
            List of ScoredMemory objects, sorted by final_score descending.
        """
        scored = [
            self.score(memory, similarity)
            for memory, similarity in memories_with_similarity
        ]
        scored.sort(key=lambda s: s.final_score, reverse=True)
        return scored
