"""Memory Manager — the orchestrator that ties everything together.

This is the brain of memsory. It coordinates:
- Extraction: conversation text → structured memories
- Embedding: memory text → vector representation
- Deduplication: check if we already have this memory (reinforce vs create)
- Storage: persist to Redis (JSON + vector index)
- Recall: query → find relevant memories → score → rank → return
- Audit: log every operation

Flow for ADDING a memory:
    text → extract facts → for each fact:
        → hash content (cheap dedup check)
        → if exact match exists → reinforce existing memory
        → if no exact match → embed text → check vector similarity
            → if similar memory exists (>threshold) → reinforce it
            → if truly new → create new memory, embed, store

Flow for RECALLING memories:
    query → embed query → vector search (top K) → fetch full memories
    → score each (similarity + reputation + recency) → rank → return top N
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

import redis.asyncio as aioredis

from memsory.engine.decay import DecayService
from memsory.engine.embedder import EmbeddingService
from memsory.engine.extractor import ExtractedMemory, ExtractionService
from memsory.engine.scorer import RelevanceScorer, ScoredMemory
from memsory.models.config import MemsoryConfig
from memsory.models.memory import Memory, MemoryType
from memsory.models.user import UserMetadata, UserProfile
from memsory.storage.redis_store import RedisStorage
from memsory.storage.redis_stream import RedisAuditLog
from memsory.storage.redis_vector import RedisVectorStore
from memsory.utils.hashing import content_hash

logger = logging.getLogger("memsory.engine.manager")


class MemoryManager:
    """Orchestrates all memory operations.

    This is the main internal engine. The public-facing MemoryClient
    (Phase 3) will wrap this with a simpler API.

    Usage:
        manager = MemoryManager(config, redis_client)
        await manager.initialize()  # creates vector index

        # Add memories from text
        added = await manager.add_memories("alice", "I'm a Python dev in Berlin")

        # Recall relevant memories
        results = await manager.recall("alice", "what does the user do?", top_k=5)

        # Get user profile
        profile = await manager.get_user_profile("alice")
    """

    def __init__(self, config: MemsoryConfig, redis_client: aioredis.Redis) -> None:  # type: ignore[type-arg]
        self._config = config

        # Storage layer
        self._store = RedisStorage(client=redis_client, config=config)
        self._vectors = RedisVectorStore(client=redis_client, config=config)
        self._audit = RedisAuditLog(client=redis_client, config=config)

        # Intelligence layer
        self._embedder = EmbeddingService(config)
        self._extractor = ExtractionService(config)
        self._scorer = RelevanceScorer(config)
        self._decay = DecayService(config)

    async def initialize(self) -> None:
        """Initialize the system — create vector index if needed.

        Call this once at startup.
        """
        await self._vectors.create_index()
        logger.info("MemoryManager initialized (prefix=%s)", self._config.redis_key_prefix)

    # ── ADD MEMORIES ─────────────────────────────────────────────

    async def add_memories(
        self,
        user_id: str,
        text: str,
    ) -> list[Memory]:
        """Extract and store memories from text.

        This is the main "learn about the user" operation. It:
        1. Uses GPT to extract structured facts from the text
        2. For each extracted fact, deduplicates against existing memories
        3. Either reinforces existing memories or creates new ones
        4. Embeds and stores everything in Redis

        Args:
            user_id: The user this text is about.
            text: Conversation text or message to extract from.

        Returns:
            List of Memory objects that were created or reinforced.
        """
        # Step 1: Extract structured facts from text
        extracted = await self._extractor.extract(text)
        if not extracted:
            logger.debug("No memories extracted for user=%s", user_id)
            return []

        logger.info("Extracted %d memories for user=%s", len(extracted), user_id)

        # Step 2: Process each extracted memory
        results: list[Memory] = []
        for item in extracted:
            memory = await self._process_extracted_memory(user_id, item)
            if memory is not None:
                results.append(memory)

        # Step 3: Update user metadata
        await self._ensure_user_metadata(user_id, new_memories=len(results))

        return results

    async def add_memories_from_conversation(
        self,
        user_id: str,
        messages: list[dict[str, str]],
    ) -> list[Memory]:
        """Extract and store memories from a conversation history.

        Args:
            user_id: The user this conversation is about.
            messages: List of message dicts with "role" and "content" keys.

        Returns:
            List of Memory objects created or reinforced.
        """
        extracted = await self._extractor.extract_from_conversation(messages)
        if not extracted:
            return []

        results: list[Memory] = []
        for item in extracted:
            memory = await self._process_extracted_memory(user_id, item)
            if memory is not None:
                results.append(memory)

        await self._ensure_user_metadata(user_id, new_memories=len(results))
        return results

    async def _process_extracted_memory(
        self,
        user_id: str,
        item: ExtractedMemory,
    ) -> Memory | None:
        """Process a single extracted memory — dedup, embed, store.

        Returns the created/reinforced Memory, or None if skipped.
        """
        c_hash = content_hash(item.content)

        # Dedup check 1: exact content hash
        existing_id = await self._vectors.find_similar_by_hash(c_hash, user_id)
        if existing_id is not None:
            return await self._reinforce_memory(existing_id)

        # Dedup check 2: semantic similarity (costs an embedding API call)
        embedding = await self._embedder.embed(item.content)
        similar = await self._vectors.search(
            query_embedding=embedding,
            user_id=user_id,
            top_k=1,
        )

        if similar:
            best_id, best_similarity = similar[0]
            if best_similarity >= self._config.similarity_threshold:
                return await self._reinforce_memory(best_id)

        # Truly new memory — create it
        logger.debug("New memory for user=%s: %s", user_id, item.content[:80])
        memory = Memory(
            user_id=user_id,
            type=item.type,
            content=item.content,
            category=item.category,
            source="extraction",
            embedding=embedding,
            points=self._config.new_memory_points,
        )

        # Store in both JSON (structured) and vector index
        await self._store.save_memory(memory)
        await self._vectors.upsert_vector(
            memory_id=memory.id,
            embedding=embedding,
            metadata={
                "user_id": user_id,
                "memory_type": memory.type.value,
                "content_hash": c_hash,
            },
        )

        # Audit log
        await self._audit.log_event(
            event_type="memory_created",
            user_id=user_id,
            data={
                "memory_id": memory.id,
                "type": memory.type.value,
                "content": memory.content[:100],
            },
        )

        return memory

    async def _reinforce_memory(self, memory_id: str) -> Memory | None:
        """Reinforce an existing memory — it was mentioned again."""
        memory = await self._store.get_memory(memory_id)
        if memory is None:
            return None

        memory.reinforce(points=self._config.reinforcement_points)
        await self._store.save_memory(memory)
        logger.debug("Reinforced memory=%s (points=%d)", memory_id, memory.points)

        await self._audit.log_event(
            event_type="memory_reinforced",
            user_id=memory.user_id,
            data={
                "memory_id": memory.id,
                "new_points": str(memory.points),
                "reinforcement_count": str(memory.reinforcement_count),
            },
        )

        return memory

    # ── RECALL MEMORIES ──────────────────────────────────────────

    async def recall(
        self,
        user_id: str,
        query: str,
        top_k: int | None = None,
    ) -> list[ScoredMemory]:
        """Recall the most relevant memories for a query.

        This is the main "what do we know?" operation. It:
        1. Embeds the query text
        2. Searches the vector index for similar memories
        3. Fetches full memory objects
        4. Scores each one (similarity + reputation + recency)
        5. Returns ranked results

        Args:
            user_id: The user to recall memories for.
            query: The query text (e.g. "what programming language does user prefer?")
            top_k: Number of results to return (default from config).

        Returns:
            List of ScoredMemory objects, ranked by relevance.
        """
        if top_k is None:
            top_k = self._config.default_top_k

        # Step 1: Embed the query
        query_embedding = await self._embedder.embed(query)

        # Step 2: Vector search — find candidate memories
        # Search for more than top_k to give the scorer room to rerank
        search_k = min(top_k * 3, 50)
        candidates = await self._vectors.search(
            query_embedding=query_embedding,
            user_id=user_id,
            top_k=search_k,
        )

        if not candidates:
            return []

        # Step 3: Fetch full memory objects
        memories_with_sim: list[tuple[Memory, float]] = []
        for memory_id, similarity in candidates:
            memory = await self._store.get_memory(memory_id)
            if memory is not None:
                memory.record_access()
                await self._store.save_memory(memory)  # persist access count
                memories_with_sim.append((memory, similarity))

        # Step 4: Score and rank
        scored = self._scorer.score_and_rank(memories_with_sim)

        # Step 5: Audit
        result_ids = [s.memory.id for s in scored[:top_k]]
        await self._audit.log_event(
            event_type="memory_recalled",
            user_id=user_id,
            data={
                "query": query[:100],
                "results_count": str(len(result_ids)),
                "top_memory_ids": ",".join(result_ids[:3]),
            },
        )

        return scored[:top_k]

    # ── USER PROFILE ─────────────────────────────────────────────

    async def get_user_profile(self, user_id: str) -> UserProfile:
        """Build a compiled profile from a user's memories.

        Reads all memories, groups by type, and produces a UserProfile
        that can be rendered as text for an LLM prompt.
        """
        memories = await self._store.get_user_memories(user_id)

        facts: list[str] = []
        preferences: list[str] = []
        patterns: list[str] = []

        # Sort by effective score so most relevant memories come first
        for mem in memories:
            score = self._decay.compute_effective_score(mem)
            if score < 0.1:
                continue  # skip almost-forgotten memories

            if mem.type == MemoryType.FACT:
                facts.append(mem.content)
            elif mem.type == MemoryType.PREFERENCE:
                preferences.append(mem.content)
            elif mem.type == MemoryType.PATTERN:
                patterns.append(mem.content)

        metadata = await self._store.get_user_metadata(user_id)

        return UserProfile(
            user_id=user_id,
            facts=facts,
            preferences=preferences,
            patterns=patterns,
            total_memories=len(memories),
            first_seen=metadata.created_at if metadata else None,
            last_seen=metadata.last_active_at if metadata else None,
        )

    # ── DELETE ────────────────────────────────────────────────────

    async def forget(self, user_id: str, memory_id: str) -> bool:
        """Delete a specific memory.

        Removes from JSON store, vector index, and logs the deletion.
        """
        deleted = await self._store.delete_memory(memory_id)
        if not deleted:
            return False

        await self._vectors.delete_vector(memory_id)

        await self._audit.log_event(
            event_type="memory_deleted",
            user_id=user_id,
            data={"memory_id": memory_id},
        )
        return True

    async def forget_all(self, user_id: str) -> int:
        """Delete ALL memories for a user (GDPR-style wipe).

        Removes from JSON store, vector index, and logs the wipe.
        """
        # Get all memory IDs first (for vector cleanup)
        memories = await self._store.get_user_memories(user_id)

        # Delete vectors
        for mem in memories:
            await self._vectors.delete_vector(mem.id)

        # Delete all JSON documents
        count = await self._store.delete_user_memories(user_id)

        await self._audit.log_event(
            event_type="user_wiped",
            user_id=user_id,
            data={"memories_deleted": str(count)},
        )

        return count

    # ── HELPERS ───────────────────────────────────────────────────

    async def _ensure_user_metadata(self, user_id: str, new_memories: int = 0) -> None:
        """Create or update user metadata."""
        metadata = await self._store.get_user_metadata(user_id)
        if metadata is None:
            metadata = UserMetadata(user_id=user_id)

        metadata.last_active_at = datetime.now(UTC)
        metadata.memory_count = await self._store.user_memory_count(user_id)
        await self._store.save_user_metadata(metadata)
