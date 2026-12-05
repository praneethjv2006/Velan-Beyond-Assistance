"""Unit tests for SQLite long-term memory and optional ChromaDB wrapper."""

import asyncio
from pathlib import Path

from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore


def test_sqlite_memory_crud_and_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"

    async def _run() -> None:
        store1 = SQLiteMemoryStore(db_path)
        await store1.upsert_fact("user_name", "Pranav", category="profile")
        await store1.upsert_fact("favorite_music", "lo-fi beats", category="preferences")
        await store1.log_turn("thread-1", "user", "Hello Velan")
        await store1.log_turn("thread-1", "assistant", "Hello Pranav")

        # Re-open fresh instance to verify persistence across restarts
        store2 = SQLiteMemoryStore(db_path)
        fact = await store2.get_fact("user_name")
        assert fact is not None
        assert fact["value"] == "Pranav"

        matches = await store2.search_facts("lo-fi")
        assert len(matches) == 1
        assert matches[0]["key"] == "favorite_music"

        turns = await store2.get_recent_turns("thread-1")
        assert [t["role"] for t in turns] == ["user", "assistant"]
        assert turns[1]["content"] == "Hello Pranav"

        deleted = await store2.delete_fact("favorite_music")
        assert deleted is True
        assert await store2.get_fact("favorite_music") is None
        await store1.close()
        await store2.close()

    asyncio.run(_run())


def test_semantic_memory_disabled_gracefully(tmp_path: Path) -> None:
    async def _run() -> None:
        sem = SemanticMemoryStore(tmp_path / "chroma", enabled=False)
        await sem.initialize()
        assert sem.is_available is False
        assert await sem.add_memory("1", "hello") is False
        assert await sem.query_memory("hello") == []

    asyncio.run(_run())
