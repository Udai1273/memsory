"""
DEMO: Redis Streams Audit Log — Step by Step
=============================================
Run this file to see exactly what happens inside redis_stream.py

Redis Streams are like an append-only log (think: a diary you can only add to, never erase).
Perfect for audit trails, event logging, activity feeds.
"""
import asyncio
import redis.asyncio as r


# ═══════════════════════════════════════════════════════
# PART 1: Redis Streams basics (raw Redis commands)
# ═══════════════════════════════════════════════════════

async def demo_stream_basics():
    """Show raw Redis Stream commands."""
    client = r.from_url("redis://localhost:6379")
    print("=" * 60)
    print("PART 1: Redis Streams basics")
    print("=" * 60)

    stream_key = "demo:events"

    # ── XADD: Add entries to a stream ──
    # Think of each entry as a row in an infinite append-only table
    # Each entry has: auto-generated ID + field-value pairs

    print("\n  Adding 3 events to stream 'demo:events'...")

    id1 = await client.xadd(stream_key, {
        "event": "user_login",
        "user": "alice",
        "ip": "192.168.1.1",
    })
    print(f"\n  Event 1 ID: {id1}")
    print(f"    Format: <timestamp_ms>-<sequence>")
    print(f"    The timestamp IS the ID — events are auto-ordered by time!")

    await asyncio.sleep(0.01)  # tiny delay so timestamps differ

    id2 = await client.xadd(stream_key, {
        "event": "memory_created",
        "user": "alice",
        "memory_id": "mem_123",
    })
    print(f"  Event 2 ID: {id2}")

    await asyncio.sleep(0.01)

    id3 = await client.xadd(stream_key, {
        "event": "user_login",
        "user": "bob",
        "ip": "10.0.0.1",
    })
    print(f"  Event 3 ID: {id3}")

    # ── XLEN: Count entries ──
    count = await client.xlen(stream_key)
    print(f"\n  Stream length (XLEN): {count} entries")

    # ── XRANGE: Read oldest → newest ──
    print("\n  XRANGE (oldest → newest):")
    entries = await client.xrange(stream_key)
    for entry_id, fields in entries:
        print(f"    {entry_id} → {fields}")

    # ── XREVRANGE: Read newest → oldest (what we use for "recent events") ──
    print("\n  XREVRANGE (newest → oldest) — what our audit log uses:")
    entries = await client.xrevrange(stream_key, count=2)
    for entry_id, fields in entries:
        print(f"    {entry_id} → {fields}")
    print(f"    (limited to 2 most recent)")

    # ── Key differences from a List ──
    print("\n  Why Streams instead of a simple List?")
    print("    ✓ Auto-generated ordered IDs (timestamp-based)")
    print("    ✓ Consumer groups (multiple readers, each gets unique messages)")
    print("    ✓ Range queries by time (show events from last hour)")
    print("    ✓ Entries are immutable (can't modify, only append)")
    print("    ✗ Lists: no IDs, no time ranges, push/pop only")

    await client.delete(stream_key)
    await client.aclose()


# ═══════════════════════════════════════════════════════
# PART 2: Our RedisAuditLog in action
# ═══════════════════════════════════════════════════════

async def demo_audit_log():
    """Run the actual RedisAuditLog and see what happens."""
    print("\n" + "=" * 60)
    print("PART 2: RedisAuditLog in action")
    print("=" * 60)

    from memsory.models.config import MemsoryConfig
    from memsory.storage.redis_stream import RedisAuditLog

    client = r.from_url("redis://localhost:6379")
    config = MemsoryConfig(redis_key_prefix="demo_audit")
    audit = RedisAuditLog(client=client, config=config)

    # Simulate a session: alice creates memories, recalls them
    print("\n  Simulating Alice's session...\n")

    # Event 1: Memory created
    eid = await audit.log_event(
        event_type="memory_created",
        user_id="alice",
        data={"memory_id": "mem_py", "content": "User is a Python developer"},
    )
    print(f"  ✓ Logged 'memory_created'  → entry_id: {eid}")

    await asyncio.sleep(0.01)

    # Event 2: Another memory
    eid = await audit.log_event(
        event_type="memory_created",
        user_id="alice",
        data={"memory_id": "mem_berlin", "content": "User lives in Berlin"},
    )
    print(f"  ✓ Logged 'memory_created'  → entry_id: {eid}")

    await asyncio.sleep(0.01)

    # Event 3: Memory recalled
    eid = await audit.log_event(
        event_type="memory_recalled",
        user_id="alice",
        data={"memory_id": "mem_py", "query": "what does user do?"},
    )
    print(f"  ✓ Logged 'memory_recalled' → entry_id: {eid}")

    await asyncio.sleep(0.01)

    # Event 4: Memory reinforced (user repeated the Python fact)
    eid = await audit.log_event(
        event_type="memory_reinforced",
        user_id="alice",
        data={"memory_id": "mem_py", "new_points": "4"},
    )
    print(f"  ✓ Logged 'memory_reinforced' → entry_id: {eid}")

    await asyncio.sleep(0.01)

    # Event 5: Bob does something (different user)
    eid = await audit.log_event(
        event_type="memory_created",
        user_id="bob",
        data={"memory_id": "mem_bob_js", "content": "User prefers JavaScript"},
    )
    print(f"  ✓ Logged 'memory_created' (bob) → entry_id: {eid}")

    # ── Now let's query the audit log ──

    print("\n  ── Querying the audit log ──")

    # All of Alice's events
    print("\n  Alice's events (newest first):")
    alice_events = await audit.get_events(user_id="alice")
    for e in alice_events:
        print(f"    [{e['event_type']:20s}] memory={e.get('memory_id', 'N/A')}")

    # Bob's events
    print("\n  Bob's events:")
    bob_events = await audit.get_events(user_id="bob")
    for e in bob_events:
        print(f"    [{e['event_type']:20s}] memory={e.get('memory_id', 'N/A')}")

    # Global events (all users)
    print("\n  Global events (all users, newest first):")
    all_events = await audit.get_events(user_id=None)
    for e in all_events:
        print(f"    [{e['user_id']:8s}] {e['event_type']:20s} memory={e.get('memory_id', 'N/A')}")

    # Filtered: only "memory_created" events for Alice
    print("\n  Alice's 'memory_created' events only:")
    created = await audit.get_events(user_id="alice", event_type="memory_created")
    for e in created:
        print(f"    [{e['event_type']:20s}] content={e.get('content', 'N/A')}")

    # Event count
    alice_count = await audit.get_user_event_count("alice")
    bob_count = await audit.get_user_event_count("bob")
    print(f"\n  Event counts: Alice={alice_count}, Bob={bob_count}")

    # ── Show the dual-stream architecture ──
    print("\n  ── Dual-stream architecture ──")
    print(f"\n  Alice's stream:  demo_audit:audit:alice   ({alice_count} entries)")
    print(f"  Bob's stream:    demo_audit:audit:bob     ({bob_count} entries)")
    global_count = await client.xlen("demo_audit:audit:global")
    print(f"  Global stream:   demo_audit:audit:global  ({global_count} entries)")
    print(f"\n  Every event is written to BOTH the user stream AND global stream.")
    print(f"  This means:")
    print(f"    - 'Show me Alice's history' → read Alice's stream only (fast)")
    print(f"    - 'Show me everything' → read global stream (all users)")
    print(f"    - No need to scan all user streams to build a global view")

    # Cleanup
    await client.delete("demo_audit:audit:alice")
    await client.delete("demo_audit:audit:bob")
    await client.delete("demo_audit:audit:global")
    await client.aclose()


# ═══════════════════════════════════════════════════════
# PART 3: Why this matters for our memory system
# ═══════════════════════════════════════════════════════

def demo_why_audit():
    print("\n" + "=" * 60)
    print("PART 3: Why audit logging matters")
    print("=" * 60)

    print("""
  The audit log answers questions like:

  DEBUGGING:
    "Why did the LLM think Alice likes Rust?"
    → Check audit: when was 'likes Rust' created? From which conversation?
    → Was it a misextraction? Was it reinforced by mistake?

  ANALYTICS:
    "Which memory types get recalled most?"
    → Count memory_recalled events grouped by memory_type
    → Tells you if the system is mostly using facts vs preferences

  PRIVACY / GDPR:
    "Show me every time Alice's data was accessed"
    → Read Alice's stream — complete access history
    → Required for GDPR compliance (right to know who accessed your data)

  DEBUGGING THE SCORING SYSTEM:
    "Why did memory X beat memory Y in relevance?"
    → Check reinforcement history: how many times was each reinforced?
    → Check access patterns: was one recalled more than the other?

  EVENT SOURCING (future):
    → The audit log IS the source of truth
    → You can rebuild the entire memory state by replaying the events
    → Lost your Redis data? Replay the audit stream to reconstruct everything
    """)


# ═══════════════════════════════════════════════════════
# RUN ALL DEMOS
# ═══════════════════════════════════════════════════════

async def main():
    await demo_stream_basics()
    await demo_audit_log()
    demo_why_audit()

if __name__ == "__main__":
    asyncio.run(main())
