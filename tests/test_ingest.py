"""Tests for the chunker. These run without any API key (offline-safe)."""
from src.ingest import chunk_text


def test_chunk_empty_returns_nothing():
    assert chunk_text("", 100, 10) == []
    assert chunk_text("   ", 100, 10) == []


def test_chunk_shorter_than_size_is_single_chunk():
    chunks = chunk_text("hello world", 100, 10)
    assert chunks == ["hello world"]


def test_chunk_respects_size_and_overlap():
    text = "abcdefghij"  # 10 chars
    chunks = chunk_text(text, size=4, overlap=1)
    # windows: [0:4], then start=3 -> [3:7], start=6 -> [6:10]
    assert chunks == ["abcd", "defg", "ghij"]


def test_chunk_covers_all_content():
    text = "x" * 1000
    chunks = chunk_text(text, size=200, overlap=50)
    joined = set("".join(chunks))
    assert joined == {"x"}
    assert len(chunks) > 1
