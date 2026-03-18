"""Extraction service — pulls structured memories from conversations.

Uses OpenAI GPT to analyze conversation text and extract facts,
preferences, patterns, and emotional context about the user.
This is the "smart" part — turning messy human conversation into
clean, structured memory objects.
"""

from __future__ import annotations

import json

from openai import AsyncOpenAI

from memsory.models.config import MemsoryConfig
from memsory.models.memory import MemoryType

# The system prompt that teaches GPT how to extract memories.
# This is prompt engineering — the quality of extraction depends heavily on this.
EXTRACTION_PROMPT = """You are a memory extraction system. Your job is to analyze conversation text and extract structured facts about the user.

Extract ONLY information that would be useful for personalizing future interactions. Skip greetings, filler, and small talk.

For each piece of information, classify it as one of:
- "fact": A concrete fact about the user (name, job, location, skills, etc.)
- "preference": Something the user likes, dislikes, or prefers (communication style, tools, food, etc.)
- "pattern": A behavioral pattern you observe (topics they frequently discuss, how they ask questions, etc.)
- "emotion": Emotional state or sentiment expressed (frustrated, excited, confused, etc.)

Also assign a category to help organize the memory:
- For facts: "personal", "profession", "location", "skills", "education", etc.
- For preferences: "communication", "technical", "lifestyle", "food", etc.
- For patterns: "interests", "behavior", "topics", etc.
- For emotions: "sentiment", "mood", etc.

Respond with a JSON array of objects. Each object has:
- "content": The memory text (concise, third-person, e.g. "User is a backend developer")
- "type": One of "fact", "preference", "pattern", "emotion"
- "category": A sub-category string

If there is nothing worth extracting, return an empty array: []

IMPORTANT:
- Write memories in third person ("User is..." not "I am...")
- Be concise — each memory should be one clear statement
- Don't extract the same information twice
- Don't extract obvious/generic things ("User is a human")
- Prefer specific over vague ("User knows Python and Redis" over "User knows programming")"""


class ExtractedMemory:
    """A memory extracted from conversation text (not yet stored)."""

    def __init__(self, content: str, memory_type: MemoryType, category: str) -> None:
        self.content = content
        self.type = memory_type
        self.category = category

    def __repr__(self) -> str:
        return f"ExtractedMemory(type={self.type.value}, category={self.category}, content={self.content!r})"


class ExtractionService:
    """Extracts structured memories from conversation text using GPT.

    Takes raw conversation text (or a single message) and returns a list
    of ExtractedMemory objects ready to be embedded and stored.

    Usage:
        extractor = ExtractionService(config)
        memories = await extractor.extract("I'm a Python dev working in Berlin")
        # → [ExtractedMemory(type=fact, content="User is a Python developer"),
        #    ExtractedMemory(type=fact, content="User works in Berlin")]
    """

    def __init__(self, config: MemsoryConfig) -> None:
        self._client = AsyncOpenAI(api_key=config.openai_api_key)
        self._model = config.extraction_model

    async def extract(self, text: str) -> list[ExtractedMemory]:
        """Extract memories from a piece of text.

        Args:
            text: Conversation text, a user message, or any text containing
                  user information. Can be a single message or a full
                  conversation transcript.

        Returns:
            List of ExtractedMemory objects. May be empty if nothing
            worth remembering was found.
        """
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": EXTRACTION_PROMPT},
                {"role": "user", "content": f"Extract memories from this text:\n\n{text}"},
            ],
            temperature=0.1,  # low temperature = more deterministic/consistent extractions
            response_format={"type": "json_object"},
        )

        raw_content = response.choices[0].message.content
        if not raw_content:
            return []

        return self._parse_response(raw_content)

    async def extract_from_conversation(
        self,
        messages: list[dict[str, str]],
    ) -> list[ExtractedMemory]:
        """Extract memories from a list of conversation messages.

        Args:
            messages: List of message dicts with "role" and "content" keys.
                      e.g. [{"role": "user", "content": "I love Python"},
                            {"role": "assistant", "content": "Great choice!"}]

        Returns:
            List of ExtractedMemory objects.
        """
        # Format conversation as readable text
        lines: list[str] = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            lines.append(f"{role}: {content}")

        conversation_text = "\n".join(lines)
        return await self.extract(conversation_text)

    def _parse_response(self, raw_json: str) -> list[ExtractedMemory]:
        """Parse GPT's JSON response into ExtractedMemory objects.

        Handles messy LLM output gracefully — if the JSON is malformed
        or a field is missing, we skip that entry rather than crashing.
        """
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError:
            return []

        # GPT might return {"memories": [...]} or just [...]
        if isinstance(data, dict):
            # Look for the array inside the dict
            for key in ("memories", "extracted", "results", "items"):
                if key in data and isinstance(data[key], list):
                    data = data[key]
                    break
            else:
                # If no known key, try the first list value
                for value in data.values():
                    if isinstance(value, list):
                        data = value
                        break
                else:
                    return []

        if not isinstance(data, list):
            return []

        memories: list[ExtractedMemory] = []
        valid_types = {t.value for t in MemoryType}

        for item in data:
            if not isinstance(item, dict):
                continue

            content = item.get("content", "").strip()
            raw_type = item.get("type", "").strip().lower()
            category = item.get("category", "general").strip().lower()

            # Skip invalid entries
            if not content or raw_type not in valid_types:
                continue

            # Skip summaries from extraction (those are generated separately)
            if raw_type == "summary":
                continue

            memories.append(ExtractedMemory(
                content=content,
                memory_type=MemoryType(raw_type),
                category=category,
            ))

        return memories
