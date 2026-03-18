"""FastAPI application — REST API for memsory.

Exposes the MemoryClient through HTTP endpoints. Run with:
    uvicorn memsory.server.app:app --reload

Or programmatically:
    from memsory.server.app import create_app
    app = create_app(config)

Endpoints:
    POST   /users/{user_id}/memories              — add memories from text
    POST   /users/{user_id}/memories/conversation  — add memories from conversation
    POST   /users/{user_id}/recall                 — recall relevant memories
    GET    /users/{user_id}/profile                — get user profile
    DELETE /users/{user_id}/memories/{memory_id}   — forget a specific memory
    DELETE /users/{user_id}/memories               — forget all user memories
    GET    /health                                 — health check
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Path

from memsory.client import MemoryClient
from memsory.models.config import MemsoryConfig
from memsory.server.schemas import (
    AddConversationRequest,
    AddMemoryRequest,
    AddMemoryResponse,
    ForgetResponse,
    HealthResponse,
    MemoryResponse,
    ProfileResponse,
    RecallRequest,
    ScoredMemoryResponse,
)

# ── Global state ─────────────────────────────────────────────────
# The MemoryClient lives for the lifetime of the server process.
# FastAPI's lifespan handles connect/close.

_client: MemoryClient | None = None


def _get_client() -> MemoryClient:
    if _client is None:
        msg = "Server not initialized"
        raise RuntimeError(msg)
    return _client


# ── Helpers ──────────────────────────────────────────────────────


def _memory_to_response(mem: object) -> MemoryResponse:
    """Convert internal Memory to API response model."""
    from memsory.models.memory import Memory

    assert isinstance(mem, Memory)
    return MemoryResponse(
        id=mem.id,
        user_id=mem.user_id,
        type=mem.type,
        content=mem.content,
        category=mem.category,
        points=mem.points,
        reinforcement_count=mem.reinforcement_count,
        created_at=mem.created_at,
        updated_at=mem.updated_at,
    )


def _scored_to_response(scored: object) -> ScoredMemoryResponse:
    """Convert internal ScoredMemory to API response model."""
    from memsory.engine.scorer import ScoredMemory

    assert isinstance(scored, ScoredMemory)
    return ScoredMemoryResponse(
        memory=_memory_to_response(scored.memory),
        similarity=round(scored.similarity, 4),
        reputation=round(scored.reputation, 4),
        final_score=round(scored.final_score, 4),
    )


# ── App factory ──────────────────────────────────────────────────


def create_app(config: MemsoryConfig | None = None) -> FastAPI:
    """Create a FastAPI app with the given config.

    If config is None, MemsoryConfig() defaults are used (reads from
    environment variables via pydantic-settings if available, otherwise
    uses hardcoded defaults).
    """
    resolved_config = config or MemsoryConfig()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        global _client
        _client = MemoryClient(resolved_config)
        await _client.connect()
        yield
        await _client.close()
        _client = None

    application = FastAPI(
        title="memsory",
        description="Persistent cross-session memory for LLMs.",
        version="0.1.0",
        lifespan=lifespan,
    )

    _register_routes(application)
    return application


def _register_routes(application: FastAPI) -> None:
    """Register all API routes on the FastAPI app."""

    # ── Root ─────────────────────────────────────────────────

    @application.get(
        "/",
        tags=["system"],
        summary="memsory root",
        include_in_schema=False,  # hide from Swagger — it's more fun that way
    )
    async def root() -> dict[str, object]:
        return {
            "name": "memsory",
            "tagline": "Persistent cross-session memory for LLMs.",
            "docs": "/docs",
            "health": "/health",
            "hint": "There might be a /remember-me around here. Just saying.",
        }

    # ── Secret easter egg ─────────────────────────────────────
    # Not in the README. Not in the docs. You found it. Nice work.

    @application.get(
        "/remember-me",
        tags=["system"],
        summary="You found the easter egg. Hi.",
        include_in_schema=False,
    )
    async def remember_me() -> dict[str, str]:
        return {
            "message": "Hey. We see you.",
            "note": "memsory was built by someone who got tired of LLMs asking 'so, what do you do?' every single session.",
            "philosophy": "Every conversation should feel like it continues, not restarts.",
            "secret": "The port 8230 is just someone's birthday. We're not saying whose.",
            "you": "curious, clearly. we like that.",
        }

    # ── Add memories from text ───────────────────────────────

    @application.post(
        "/users/{user_id}/memories",
        response_model=AddMemoryResponse,
        tags=["memories"],
        summary="Extract and store memories from text",
    )
    async def add_memories(
        user_id: str = Path(min_length=1, max_length=200),
        body: AddMemoryRequest = ...,
    ) -> AddMemoryResponse:
        client = _get_client()
        memories = await client.add(user_id, body.text)
        return AddMemoryResponse(
            memories_processed=len(memories),
            memories=[_memory_to_response(m) for m in memories],
        )

    # ── Add memories from conversation ───────────────────────

    @application.post(
        "/users/{user_id}/memories/conversation",
        response_model=AddMemoryResponse,
        tags=["memories"],
        summary="Extract and store memories from a conversation",
    )
    async def add_conversation(
        user_id: str = Path(min_length=1, max_length=200),
        body: AddConversationRequest = ...,
    ) -> AddMemoryResponse:
        client = _get_client()
        messages = [{"role": m.role, "content": m.content} for m in body.messages]
        memories = await client.add_conversation(user_id, messages)
        return AddMemoryResponse(
            memories_processed=len(memories),
            memories=[_memory_to_response(m) for m in memories],
        )

    # ── Recall memories ──────────────────────────────────────

    @application.post(
        "/users/{user_id}/recall",
        response_model=list[ScoredMemoryResponse],
        tags=["recall"],
        summary="Recall relevant memories about a user",
    )
    async def recall_memories(
        user_id: str = Path(min_length=1, max_length=200),
        body: RecallRequest = ...,
    ) -> list[ScoredMemoryResponse]:
        client = _get_client()
        results = await client.recall(user_id, body.query, top_k=body.top_k)
        return [_scored_to_response(r) for r in results]

    # ── User profile ─────────────────────────────────────────

    @application.get(
        "/users/{user_id}/profile",
        response_model=ProfileResponse,
        tags=["profile"],
        summary="Get compiled user profile",
    )
    async def get_profile(
        user_id: str = Path(min_length=1, max_length=200),
    ) -> ProfileResponse:
        client = _get_client()
        profile = await client.profile(user_id)
        return ProfileResponse(
            user_id=profile.user_id,
            facts=profile.facts,
            preferences=profile.preferences,
            patterns=profile.patterns,
            total_memories=profile.total_memories,
            first_seen=profile.first_seen,
            last_seen=profile.last_seen,
            prompt_text=profile.to_prompt_text(),
        )

    # ── Delete single memory ─────────────────────────────────

    @application.delete(
        "/users/{user_id}/memories/{memory_id}",
        response_model=ForgetResponse,
        tags=["memories"],
        summary="Delete a specific memory",
    )
    async def forget_memory(
        user_id: str = Path(min_length=1, max_length=200),
        memory_id: str = Path(min_length=1, max_length=200),
    ) -> ForgetResponse:
        client = _get_client()
        deleted = await client.forget(user_id, memory_id)
        return ForgetResponse(deleted=deleted)

    # ── Delete all user memories (GDPR wipe) ─────────────────

    @application.delete(
        "/users/{user_id}/memories",
        response_model=ForgetResponse,
        tags=["memories"],
        summary="Delete ALL memories for a user",
    )
    async def forget_all(
        user_id: str = Path(min_length=1, max_length=200),
    ) -> ForgetResponse:
        client = _get_client()
        count = await client.forget_all(user_id)
        return ForgetResponse(count=count)

    # ── Health ───────────────────────────────────────────────

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["system"],
        summary="Health check",
    )
    async def health_check() -> HealthResponse:
        client = _get_client()
        info = await client.health()
        return HealthResponse(**info)  # type: ignore[arg-type]


# Default app instance — used by `uvicorn memsory.server.app:app`
app = create_app()
