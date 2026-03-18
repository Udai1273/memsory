"""CLI entry point for the memsory server.

Run with:
    memsory-server                     # defaults: localhost:8230
    memsory-server --host 0.0.0.0      # all interfaces
    memsory-server --port 9000         # custom port
    memsory-server --reload            # auto-reload on code changes
"""

from __future__ import annotations

import argparse
import random
import sys

_BOOT_MESSAGES = [
    "Booting up. Your AI will remember this.",
    "Warming up the hippocampus... (it's Redis, but still).",
    "Teaching your LLM to remember. Finally.",
    "No more goldfish mode. We're in elephant mode now.",
    "Loading memories. Don't worry, we forgot the embarrassing ones.",
    "Initializing. Your AI is taking notes.",
    "Ready to remember things your users will eventually regret sharing.",
    "Memory online. Forgetting is no longer the default.",
    "Vectors aligned. Reputation scores ready. Let's go.",
    "Your users deserve to be remembered. Probably.",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="memsory-server",
        description="Start the memsory REST API server.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8230, help="Bind port (default: 8230)")
    parser.add_argument("--reload", action="store_true", help="Auto-reload on code changes")

    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError:
        print("uvicorn is required to run the server. Install with:")
        print('  pip install "memsory[server]"')
        sys.exit(1)

    print(f"\n  memsory  ·  {random.choice(_BOOT_MESSAGES)}")
    print(f"  http://{args.host}:{args.port}  ·  docs → /docs\n")

    uvicorn.run(
        "memsory.server.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
