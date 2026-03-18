"""Content hashing for memory deduplication."""

from __future__ import annotations

import hashlib


def content_hash(text: str) -> str:
    """Generate a deterministic hash of memory content.

    Used for quick exact-match dedup before doing expensive vector similarity.
    Normalizes whitespace and lowercases before hashing.

    Args:
        text: The memory content string.

    Returns:
        A hex digest string (SHA-256, first 16 chars for compactness).
    """
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
