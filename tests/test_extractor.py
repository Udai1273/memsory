"""Tests for the extraction service — parsing GPT responses into structured memories."""

from __future__ import annotations

import json

from memsory.engine.extractor import ExtractedMemory, ExtractionService
from memsory.models.config import MemsoryConfig
from memsory.models.memory import MemoryType


def _make_extractor() -> ExtractionService:
    config = MemsoryConfig(openai_api_key="test-key")
    return ExtractionService(config)


class TestParseResponse:
    """Test _parse_response which handles messy LLM JSON output."""

    def test_parse_valid_array(self) -> None:
        extractor = _make_extractor()
        raw = json.dumps([
            {"content": "User is a Python developer", "type": "fact", "category": "profession"},
            {"content": "User prefers dark mode", "type": "preference", "category": "technical"},
        ])
        result = extractor._parse_response(raw)

        assert len(result) == 2
        assert result[0].content == "User is a Python developer"
        assert result[0].type == MemoryType.FACT
        assert result[0].category == "profession"
        assert result[1].type == MemoryType.PREFERENCE

    def test_parse_wrapped_in_object(self) -> None:
        """GPT sometimes wraps the array in an object like {"memories": [...]}."""
        extractor = _make_extractor()
        raw = json.dumps({
            "memories": [
                {"content": "User lives in Berlin", "type": "fact", "category": "location"},
            ]
        })
        result = extractor._parse_response(raw)

        assert len(result) == 1
        assert result[0].content == "User lives in Berlin"

    def test_parse_empty_array(self) -> None:
        extractor = _make_extractor()
        result = extractor._parse_response("[]")
        assert result == []

    def test_parse_empty_object_with_array(self) -> None:
        extractor = _make_extractor()
        result = extractor._parse_response('{"memories": []}')
        assert result == []

    def test_parse_invalid_json(self) -> None:
        extractor = _make_extractor()
        result = extractor._parse_response("not json at all")
        assert result == []

    def test_parse_skips_invalid_entries(self) -> None:
        """Missing required fields should be skipped, not crash."""
        extractor = _make_extractor()
        raw = json.dumps([
            {"content": "Valid memory", "type": "fact", "category": "general"},
            {"type": "fact"},  # missing content
            {"content": "Also valid", "type": "preference", "category": "lifestyle"},
        ])
        result = extractor._parse_response(raw)

        assert len(result) == 2
        assert result[0].content == "Valid memory"
        assert result[1].content == "Also valid"

    def test_parse_unknown_type_defaults(self) -> None:
        """Unknown memory type should default or be skipped gracefully."""
        extractor = _make_extractor()
        raw = json.dumps([
            {"content": "Something", "type": "unknown_type", "category": "general"},
        ])
        result = extractor._parse_response(raw)
        # Should either skip or default — not crash
        assert isinstance(result, list)

    def test_parse_emotion_type(self) -> None:
        extractor = _make_extractor()
        raw = json.dumps([
            {"content": "User seems frustrated with slow builds", "type": "emotion", "category": "sentiment"},
        ])
        result = extractor._parse_response(raw)

        assert len(result) == 1
        assert result[0].type == MemoryType.EMOTION

    def test_parse_pattern_type(self) -> None:
        extractor = _make_extractor()
        raw = json.dumps([
            {"content": "User frequently asks about Redis", "type": "pattern", "category": "interests"},
        ])
        result = extractor._parse_response(raw)

        assert len(result) == 1
        assert result[0].type == MemoryType.PATTERN


class TestExtractedMemory:
    """Test the ExtractedMemory data class."""

    def test_repr(self) -> None:
        em = ExtractedMemory("User likes Python", MemoryType.PREFERENCE, "technical")
        r = repr(em)
        assert "preference" in r
        assert "technical" in r
        assert "User likes Python" in r

    def test_attributes(self) -> None:
        em = ExtractedMemory("User is 25", MemoryType.FACT, "personal")
        assert em.content == "User is 25"
        assert em.type == MemoryType.FACT
        assert em.category == "personal"
