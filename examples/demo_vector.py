"""
DEMO: Redis Vector Store — Step by Step
========================================
Run this file to see exactly what happens inside redis_vector.py

This simulates what happens when:
1. A memory is created (text → embedding → stored in Redis)
2. A search query comes in (text → embedding → find similar memories)
"""
import asyncio
import struct
import redis.asyncio as r


# ═══════════════════════════════════════════════════════
# PART 1: Understanding Redis HASH (where vectors live)
# ═══════════════════════════════════════════════════════

async def demo_redis_hash():
    """Redis HASH = a dictionary stored at a key."""
    client = r.from_url("redis://localhost:6379")
    print("=" * 60)
    print("PART 1: Redis HASH basics")
    print("=" * 60)

    # A HASH is like a Python dict that lives in Redis
    # Key: "demo:person:alice"
    # Value: { "name": "Alice", "age": "30", "city": "Berlin" }
    
    await client.hset("demo:person:alice", mapping={
        "name": "Alice",
        "age": "30",
        "city": "Berlin",
    })

    # Get one field
    name = await client.hget("demo:person:alice", "name")
    print(f"\n  HGET 'name' → {name}")

    # Get ALL fields
    everything = await client.hgetall("demo:person:alice")
    print(f"  HGETALL     → {everything}")

    # In our vector store, instead of name/age/city, each HASH stores:
    #   user_id: "alice"
    #   memory_type: "fact"
    #   content_hash: "abc123..."
    #   embedding: <binary blob of 1536 floats>

    await client.delete("demo:person:alice")
    await client.aclose()


# ═══════════════════════════════════════════════════════
# PART 2: How text becomes a vector (embeddings concept)
# ═══════════════════════════════════════════════════════

def demo_embeddings_concept():
    """Explain what embeddings are with tiny fake vectors."""
    print("\n" + "=" * 60)
    print("PART 2: What are embeddings?")
    print("=" * 60)

    # In reality, OpenAI turns text into 1536-dimensional vectors.
    # For this demo, let's use tiny 4-dimensional fake vectors.
    
    # Imagine each dimension represents a concept:
    # [technology, food, location, emotion]
    
    python_dev = [0.9, 0.1, 0.2, 0.1]      # "User is a Python developer"
    rust_dev   = [0.85, 0.1, 0.15, 0.1]     # "User is a Rust developer"  
    likes_sushi = [0.1, 0.9, 0.3, 0.2]      # "User likes sushi"
    lives_berlin = [0.2, 0.3, 0.95, 0.1]    # "User lives in Berlin"
    
    print(f"\n  'Python developer' → {python_dev}")
    print(f"  'Rust developer'   → {rust_dev}")
    print(f"  'Likes sushi'      → {likes_sushi}")
    print(f"  'Lives in Berlin'  → {lives_berlin}")
    
    # Now someone asks: "What does the user code in?"
    query = [0.88, 0.05, 0.1, 0.05]  # high technology, low everything else
    print(f"\n  Query: 'What does user code in?' → {query}")
    
    # Cosine similarity: how aligned are two vectors?
    import math
    def cosine_sim(a, b):
        dot = sum(x*y for x,y in zip(a, b))
        mag_a = math.sqrt(sum(x*x for x in a))
        mag_b = math.sqrt(sum(x*x for x in b))
        return dot / (mag_a * mag_b)
    
    print(f"\n  Similarity to 'Python developer': {cosine_sim(query, python_dev):.3f}  ← HIGHEST (most relevant)")
    print(f"  Similarity to 'Rust developer':   {cosine_sim(query, rust_dev):.3f}  ← also high (same topic)")
    print(f"  Similarity to 'Likes sushi':      {cosine_sim(query, likes_sushi):.3f}  ← low (different topic)")
    print(f"  Similarity to 'Lives in Berlin':  {cosine_sim(query, lives_berlin):.3f}  ← low (different topic)")
    
    print("\n  → The system returns 'Python developer' and 'Rust developer' as top matches!")
    print("  → This is what our vector store does with RediSearch, but with 1536 dimensions")


# ═══════════════════════════════════════════════════════
# PART 3: How floats become bytes (struct.pack)
# ═══════════════════════════════════════════════════════

def demo_bytes_conversion():
    """Show how we convert Python floats to bytes for Redis storage."""
    print("\n" + "=" * 60)
    print("PART 3: Float → Bytes conversion (struct.pack)")
    print("=" * 60)
    
    # Python float: 0.5
    # But Redis needs raw bytes. Why?
    # Because storing [0.1, 0.2, 0.3, ...] as a string would be:
    #   "[0.1, 0.2, 0.3]" = 15 bytes for 3 numbers
    # As binary float32:
    #   12 bytes for 3 numbers (4 bytes each)
    # For 1536 dimensions: string = ~10KB vs binary = 6KB. Binary wins.
    
    floats = [0.5, -0.25, 1.0]
    print(f"\n  Original floats: {floats}")
    
    # struct.pack("<3f", 0.5, -0.25, 1.0)
    #   < = little-endian (byte order — how CPU reads multi-byte numbers)
    #   3 = count of values
    #   f = float32 (4 bytes each)
    
    packed = struct.pack(f"<{len(floats)}f", *floats)
    print(f"  Packed bytes:    {packed}")
    print(f"  Byte length:     {len(packed)} bytes ({len(floats)} floats × 4 bytes)")
    
    # Unpack back to floats
    count = len(packed) // 4
    unpacked = list(struct.unpack(f"<{count}f", packed))
    print(f"  Unpacked back:   {unpacked}")
    
    # The * operator (splat):
    # struct.pack("<3f", *[0.5, -0.25, 1.0])
    # is the same as:
    # struct.pack("<3f", 0.5, -0.25, 1.0)
    # It "unpacks" the list into separate arguments


# ═══════════════════════════════════════════════════════
# PART 4: The actual vector store in action
# ═══════════════════════════════════════════════════════

async def demo_vector_store():
    """Run the actual RedisVectorStore and see what happens step by step."""
    print("\n" + "=" * 60)
    print("PART 4: RedisVectorStore in action")
    print("=" * 60)
    
    from memsory.models.config import MemsoryConfig
    from memsory.storage.redis_vector import RedisVectorStore
    
    client = r.from_url("redis://localhost:6379")
    config = MemsoryConfig(
        redis_key_prefix="demo_vec",
        embedding_dimensions=4,  # tiny vectors for demo
    )
    store = RedisVectorStore(client=client, config=config)
    
    # Step 1: Create the index
    print("\n  Step 1: Creating HNSW vector index...")
    await store.create_index()
    print("  ✓ Index 'demo_vec_vector_idx' created")
    print("    Schema: user_id TAG, memory_type TAG, embedding VECTOR(HNSW, 4-dim, COSINE)")
    
    # Step 2: Store some vectors (what happens when memories are created)
    print("\n  Step 2: Storing 3 memories for Alice...")
    
    memories = [
        ("mem_python", [0.9, 0.1, 0.2, 0.1], "fact",       "hash_py",   "User is a Python developer"),
        ("mem_sushi",  [0.1, 0.9, 0.3, 0.2], "preference", "hash_sushi","User likes sushi"),
        ("mem_berlin", [0.2, 0.3, 0.95, 0.1],"fact",       "hash_bln",  "User lives in Berlin"),
    ]
    
    for mem_id, embedding, mem_type, chash, description in memories:
        await store.upsert_vector(
            memory_id=mem_id,
            embedding=embedding,
            metadata={"user_id": "alice", "memory_type": mem_type, "content_hash": chash},
        )
        # Show what's actually stored in Redis
        raw = await client.hgetall(f"demo_vec:vec:{mem_id}")
        print(f"\n    Stored '{description}'")
        print(f"    Redis key: demo_vec:vec:{mem_id}")
        print(f"    Fields: user_id={raw.get(b'user_id')}, memory_type={raw.get(b'memory_type')}")
        print(f"    Embedding: {len(raw.get(b'embedding', b''))} bytes (4 floats × 4 bytes = 16)")
    
    # Store one for Bob (to show user isolation)
    await store.upsert_vector(
        memory_id="mem_bob_js",
        embedding=[0.88, 0.1, 0.15, 0.1],
        metadata={"user_id": "bob", "memory_type": "fact", "content_hash": "hash_js"},
    )
    print(f"\n    Also stored Bob's memory: 'Bob is a JS developer'")
    
    # Step 3: Search!
    print("\n  Step 3: Searching — 'What does alice work with?'")
    
    import asyncio
    await asyncio.sleep(0.3)  # let index catch up
    
    query = [0.88, 0.05, 0.1, 0.05]  # tech-focused query
    results = await store.search(query_embedding=query, user_id="alice", top_k=3)
    
    # Map memory IDs to descriptions for display
    id_to_desc = {
        "mem_python": "User is a Python developer",
        "mem_sushi": "User likes sushi",
        "mem_berlin": "User lives in Berlin",
        "mem_bob_js": "Bob is a JS developer",
    }
    
    print(f"    Query vector: {query}")
    print(f"    Results (top 3 for 'alice' only):")
    for mem_id, similarity in results:
        desc = id_to_desc.get(mem_id, mem_id)
        print(f"      {similarity:.3f}  {desc}")
    
    print(f"\n    Notice: Bob's JS memory does NOT appear — filtered by user_id!")
    
    # Step 4: Hash-based dedup lookup
    print("\n  Step 4: Dedup check — does 'hash_py' already exist for alice?")
    found = await store.find_similar_by_hash("hash_py", "alice")
    print(f"    Found: {found}  (→ reinforce instead of creating duplicate)")
    
    not_found = await store.find_similar_by_hash("hash_unknown", "alice")
    print(f"    Unknown hash: {not_found}  (→ create new memory)")
    
    # Cleanup
    for mem_id, *_ in memories:
        await client.delete(f"demo_vec:vec:{mem_id}")
    await client.delete("demo_vec:vec:mem_bob_js")
    try:
        await client.ft("demo_vec_vector_idx").dropindex(delete_documents=True)
    except Exception:
        pass
    await client.aclose()


# ═══════════════════════════════════════════════════════
# PART 5: The KNN query explained
# ═══════════════════════════════════════════════════════

def demo_query_syntax():
    """Break down the RediSearch query syntax."""
    print("\n" + "=" * 60)
    print("PART 5: Understanding the KNN query syntax")
    print("=" * 60)
    
    query_str = "(@user_id:{alice})=>[KNN 5 @embedding $query_vec AS score]"
    
    print(f"\n  Full query: {query_str}")
    print()
    print("  Breaking it down piece by piece:")
    print()
    print("  (@user_id:{alice})")
    print("    └─ Pre-filter: only look at documents where user_id tag = 'alice'")
    print("       The @ means 'field name'. The {curly braces} are for TAG values.")
    print("       This runs FIRST — narrows the search space before doing vector math.")
    print()
    print("  =>")
    print("    └─ Arrow operator: 'then apply this vector search to the filtered results'")
    print()
    print("  [KNN 5 @embedding $query_vec AS score]")
    print("    └─ KNN = K-Nearest Neighbors")
    print("       5 = return top 5 results")
    print("       @embedding = the vector field to search")
    print("       $query_vec = placeholder for the query vector (passed as binary bytes)")
    print("       AS score = name the distance result 'score' so we can read it")
    print()
    print("  .sort_by('score')   → sort by distance (ascending = closest first)")
    print("  .return_fields('score')  → only return the score, not all hash fields")
    print("  .dialect(2)  → use RediSearch query dialect v2 (needed for vector queries)")


# ═══════════════════════════════════════════════════════
# RUN ALL DEMOS
# ═══════════════════════════════════════════════════════

async def main():
    await demo_redis_hash()
    demo_embeddings_concept()
    demo_bytes_conversion()
    await demo_vector_store()
    demo_query_syntax()

if __name__ == "__main__":
    asyncio.run(main())
