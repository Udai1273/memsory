"""Configuration for memsory."""

from __future__ import annotations

import os

from pydantic import BaseModel, Field


class MemsoryConfig(BaseModel):
    """Central configuration for a memsory instance.

    All values have sensible defaults. Override via constructor or env vars.
    """

    # Redis
    redis_url: str = Field(default="redis://localhost:6379", description="Redis connection URL")
    redis_key_prefix: str = Field(default="memsory", description="Prefix for all Redis keys")

    # OpenAI
    openai_api_key: str = Field(default="", description="OpenAI API key")
    embedding_model: str = Field(
        default="text-embedding-3-small", description="OpenAI embedding model"
    )
    embedding_dimensions: int = Field(default=1536, description="Embedding vector dimensions")
    extraction_model: str = Field(
        default="gpt-4o-mini", description="OpenAI model for memory extraction"
    )

    def model_post_init(self, __context: object) -> None:
        """Auto-read from environment variables if not set explicitly."""
        if not self.openai_api_key:
            self.openai_api_key = os.environ.get("OPENAI_API_KEY", "")
        if self.redis_url == "redis://localhost:6379":
            self.redis_url = os.environ.get("REDIS_URL", self.redis_url)

    # Scoring — the reputation system
    new_memory_points: int = Field(
        default=3, description="Points assigned when a memory is first created (recency bonus)"
    )
    reinforcement_points: int = Field(
        default=1, description="Points added when an existing memory is reinforced"
    )
    decay_lambda: float = Field(
        default=0.001,
        description="Decay rate (λ) for exponential decay. Higher = faster forgetting.",
    )

    # Similarity
    similarity_threshold: float = Field(
        default=0.85,
        description=(
            "Cosine similarity threshold for considering two memories as duplicates. "
            "Above this threshold, reinforce instead of creating new."
        ),
    )
    default_top_k: int = Field(
        default=5, description="Default number of memories to return on recall"
    )

    # Audit log
    stream_max_len: int = Field(
        default=10000,
        description=(
            "Max entries per audit stream. Oldest entries are auto-trimmed. "
            "Uses approximate trimming (~) for performance. 0 = no limit."
        ),
    )
