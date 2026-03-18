"""Pydantic models for API request/response serialization.

These are separate from the internal models (memsory.models) because
the API surface is different from the internal data model:
- Internal Memory has embeddings, access counts, etc.
- API MemoryResponse exposes only what the consumer needs.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from memsory.models.memory import MemoryType

# ── Request Models ───────────────────────────────────────────────


class AddMemoryRequest(BaseModel):
    """Request body for POST /users/{user_id}/memories."""

    text: str = Field(
        min_length=1,
        max_length=10000,
        description="Text containing information about the user.",
        examples=["I'm a Python developer working in Berlin. I prefer dark mode."],
    )


class MessageItem(BaseModel):
    """A single message in a conversation."""

    role: str = Field(description="Message role: 'user', 'assistant', or 'system'.")
    content: str = Field(min_length=1, description="Message content.")


class AddConversationRequest(BaseModel):
    """Request body for POST /users/{user_id}/memories/conversation."""

    messages: list[MessageItem] = Field(
        min_length=1,
        description="Conversation messages with role and content.",
    )


class RecallRequest(BaseModel):
    """Request body for POST /users/{user_id}/recall."""

    query: str = Field(
        min_length=1,
        max_length=2000,
        description="What you want to know about the user.",
        examples=["what programming language does the user prefer?"],
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Maximum results to return (default: 5).",
    )


# ── Response Models ──────────────────────────────────────────────


class MemoryResponse(BaseModel):
    """A memory as returned by the API."""

    id: str
    user_id: str
    type: MemoryType
    content: str
    category: str
    points: int
    reinforcement_count: int
    created_at: datetime
    updated_at: datetime


class ScoredMemoryResponse(BaseModel):
    """A scored memory returned by the recall endpoint."""

    memory: MemoryResponse
    similarity: float
    reputation: float
    final_score: float


class ProfileResponse(BaseModel):
    """User profile as returned by the API."""

    user_id: str
    facts: list[str]
    preferences: list[str]
    patterns: list[str]
    total_memories: int
    first_seen: datetime | None
    last_seen: datetime | None
    prompt_text: str = Field(description="Ready-to-use text for LLM system prompts.")


class AddMemoryResponse(BaseModel):
    """Response for memory creation endpoints."""

    memories_processed: int
    memories: list[MemoryResponse]


class ForgetResponse(BaseModel):
    """Response for delete endpoints."""

    deleted: bool | None = None
    count: int | None = None


class HealthResponse(BaseModel):
    """Response for the health check endpoint."""

    status: str
    redis: str | None = None
    mood: str | None = Field(
        default=None,
        description="How memsory is feeling today. Not a serious field.",
    )
