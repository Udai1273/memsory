# memsory

**Persistent cross-session memory for LLMs.** Give your AI a memory and a personality.

memsory extracts structured facts from conversations, stores them in Redis with vector embeddings, and recalls the most relevant memories when needed — so your LLM actually *remembers* users across sessions.

> **"Like a really attentive friend who takes notes."**
> *(Unlike your Redis instance, which will immediately forget everything when it restarts.)*

---

## Why?

Every LLM starts each conversation with the memory of a goldfish. Friendly goldfish, sure — but still.

memsory fixes that. It quietly watches conversations, pulls out what actually matters (facts, preferences, patterns, emotions), and stores them in a way that can be retrieved later — fast, ranked by relevance, and ready to inject straight into a system prompt.

It won't make your AI *smarter*. But it'll make it feel like it *knows* you.

---

## Features

- **Automatic extraction** — GPT extracts facts, preferences, and patterns from conversation text
- **Smart deduplication** — content hash + vector similarity prevent duplicates; repeated facts get reinforced instead
- **Reputation scoring** — memories earn points through reinforcement and decay over time via exponential decay
- **Ranked recall** — combines vector similarity (0.6) + reputation (0.3) + recency (0.1) for relevance ranking
- **User profiles** — compiled view of what the system knows, ready to inject into LLM prompts
- **REST API** — FastAPI server so any language can use memsory over HTTP
- **GDPR-friendly** — `forget_all()` wipes everything for a user. We won't guilt trip you about it.

---

## Architecture

```
Text/Conversation
    │
    ▼
┌──────────┐     ┌───────────┐     ┌─────────────┐
│ Extractor│────▶│  Embedder │────▶│  Dedup      │
│ (GPT)    │     │ (OpenAI)  │     │ (hash+vec)  │
└──────────┘     └───────────┘     └──────┬──────┘
                                          │
                              new memory   │   existing match
                              ┌────────────┴────────────┐
                              ▼                         ▼
                     ┌──────────────┐          ┌──────────────┐
                     │ Store + Index│          │  Reinforce   │
                     │ (Redis JSON  │          │  (+1 point)  │
                     │  + Vector)   │          └──────────────┘
                     └──────────────┘

Query
    │
    ▼
┌──────────┐     ┌───────────┐     ┌─────────┐
│  Embed   │────▶│  Vector   │────▶│ Score & │────▶ Ranked Results
│  Query   │     │  Search   │     │  Rank   │
└──────────┘     └───────────┘     └─────────┘
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- [Redis Stack](https://redis.io/docs/getting-started/install-stack/) (for RedisJSON + RediSearch)
- OpenAI API key

### Install

```bash
pip install memsory
```

With the REST API server:

```bash
pip install "memsory[server]"
```

### Python SDK

```python
import asyncio
from memsory import MemoryClient, MemsoryConfig

config = MemsoryConfig(openai_api_key="sk-...")

async def main():
    async with MemoryClient(config) as client:
        # Learn about a user
        await client.add("alice", "I'm a backend developer in Berlin. I love Python and dark mode.")

        # Recall relevant memories
        results = await client.recall("alice", "what programming language does the user prefer?")
        for r in results:
            print(f"  {r.memory.content} (score: {r.final_score:.2f})")

        # Get a compiled profile for LLM prompts
        profile = await client.profile("alice")
        print(profile.to_prompt_text())

        # Forget everything (GDPR)
        await client.forget_all("alice")

asyncio.run(main())
```

### REST API

Start the server:

```bash
memsory-server                     # localhost:8230
memsory-server --host 0.0.0.0     # all interfaces
memsory-server --port 9000        # custom port
```

Then use any HTTP client:

```bash
# Add memories
curl -X POST http://localhost:8230/users/alice/memories \
  -H "Content-Type: application/json" \
  -d '{"text": "I am a Python developer in Berlin"}'

# Recall memories
curl -X POST http://localhost:8230/users/alice/recall \
  -H "Content-Type: application/json" \
  -d '{"query": "what does the user do?", "top_k": 5}'

# Get user profile
curl http://localhost:8230/users/alice/profile

# Delete all memories for a user
curl -X DELETE http://localhost:8230/users/alice/memories
```

Interactive API docs at `http://localhost:8230/docs` (Swagger UI).

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/users/{user_id}/memories` | Extract and store memories from text |
| `POST` | `/users/{user_id}/memories/conversation` | Extract from conversation messages |
| `POST` | `/users/{user_id}/recall` | Recall relevant memories |
| `GET` | `/users/{user_id}/profile` | Get compiled user profile |
| `DELETE` | `/users/{user_id}/memories/{memory_id}` | Delete a specific memory |
| `DELETE` | `/users/{user_id}/memories` | Delete all memories for a user |
| `GET` | `/health` | Health check |

> There might be a route or two in the server that aren't in this table.
> Curiosity has always been a virtue.

---

## Configuration

```python
from memsory import MemsoryConfig

config = MemsoryConfig(
    # Required
    openai_api_key="sk-...",

    # Redis
    redis_url="redis://localhost:6379",
    redis_key_prefix="memsory",

    # Models
    embedding_model="text-embedding-3-small",
    extraction_model="gpt-4o-mini",
    embedding_dimensions=1536,

    # Scoring
    new_memory_points=3,        # points for a new memory
    reinforcement_points=1,     # points added on reinforcement
    decay_lambda=0.001,         # exponential decay rate
    similarity_threshold=0.85,  # above this = "same memory"
    default_top_k=5,            # default recall results
)
```

Or set via environment variables (see `.env.example`).

---

## How Scoring Works

When memories are recalled, each one is scored:

```
final_score = 0.6 × similarity + 0.3 × normalized_reputation + 0.1 × recency
```

- **Similarity** — cosine distance from vector search (how close is the meaning?)
- **Reputation** — `points × e^(-λ × hours)` normalized with soft cap `rep/(rep+5)`
- **Recency** — `1/(1 + hours_since_access/24)` (recently accessed = bonus)

New memories start at 3 points. Each reinforcement adds 1. Unreinforced memories decay over time but are never auto-deleted.

---

## Development

```bash
git clone https://github.com/Udai1273/memsory.git
cd memsory
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,server]"

# Run tests (requires Redis Stack on localhost:6379)
pytest

# Lint
ruff check src/ tests/

# Type check
mypy src/memsory/
```

---

## Name?

**mem** + **s** + **ory** → `memsory`.

It's memory, but with an extra *s*. Why *s*? For *storage*. Or *structure*. Or *stubbornly remembering that you prefer tabs over spaces*.

Honestly it just looked right and the domain wasn't taken. We're being transparent here.

---

## License

MIT. Use it, break it, ship it, tell your friends.

We'd love to hear what you build with it, but we're not going to make a big deal about it. No newsletter signup. No "give us a star to unlock the docs". Just a library, doing its job, quietly.

*(That said — a GitHub star does make the maintainer unreasonably happy. Just saying.)*
