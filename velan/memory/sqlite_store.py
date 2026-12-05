"""Async SQLite store with persistent connection pooling and in-memory fact cache."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import aiosqlite


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SQLiteMemoryStore:
    """Async SQLite persistence for Velan long-term facts and session logs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[aiosqlite.Connection] = None
        self._lock = asyncio.Lock()
        self._facts_cache: Optional[list[dict[str, Any]]] = None

    async def initialize(self) -> None:
        """Open persistent WAL-mode connection and create tables if needed."""
        async with self._lock:
            if self._conn is not None:
                return
            conn = await aiosqlite.connect(self.db_path)
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA synchronous=NORMAL;")
            await conn.execute("PRAGMA temp_store=MEMORY;")
            await conn.execute("PRAGMA cache_size=-4000;")
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    updated_at TEXT NOT NULL
                );
                """
            )
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_logs_thread_id ON conversation_logs(thread_id, id DESC);"
            )
            await conn.commit()
            self._conn = conn

    async def close(self) -> None:
        """Close the persistent SQLite connection cleanly."""
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None
            self._facts_cache = None

    async def _get_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            await self.initialize()
        assert self._conn is not None
        return self._conn

    async def upsert_fact(self, key: str, value: str, category: str = "general") -> None:
        """Insert or update a long-term fact by normalized key."""
        conn = await self._get_conn()
        norm_key = key.strip().lower()
        async with self._lock:
            await conn.execute(
                """
                INSERT INTO facts (key, value, category, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    category = excluded.category,
                    updated_at = excluded.updated_at;
                """,
                (norm_key, value.strip(), category.strip().lower() or "general", _utc_now_iso()),
            )
            await conn.commit()
            self._facts_cache = None

    async def get_fact(self, key: str) -> dict[str, Any] | None:
        """Fetch a single stored fact by exact key."""
        conn = await self._get_conn()
        norm_key = key.strip().lower()
        async with self._lock:
            async with conn.execute(
                "SELECT key, value, category, updated_at FROM facts WHERE key = ?;",
                (norm_key,),
            ) as cursor:
                row = await cursor.fetchone()
                return dict(row) if row is not None else None

    async def search_facts(self, query: str = "", limit: int = 10) -> list[dict[str, Any]]:
        """Search facts by substring across key, value, or category (cached for empty queries)."""
        q = query.strip().lower()
        if not q and self._facts_cache is not None and len(self._facts_cache) <= limit:
            return list(self._facts_cache[:limit])

        conn = await self._get_conn()
        async with self._lock:
            if not q:
                sql = "SELECT key, value, category, updated_at FROM facts ORDER BY updated_at DESC LIMIT ?;"
                params: tuple[Any, ...] = (limit,)
            else:
                like = f"%{q}%"
                sql = """
                    SELECT key, value, category, updated_at
                    FROM facts
                    WHERE lower(key) LIKE ? OR lower(value) LIKE ? OR lower(category) LIKE ?
                    ORDER BY updated_at DESC
                    LIMIT ?;
                """
                params = (like, like, like, limit)
            async with conn.execute(sql, params) as cursor:
                rows = [dict(r) for r in await cursor.fetchall()]
                if not q:
                    self._facts_cache = list(rows)
                return rows

    async def delete_fact(self, key: str) -> bool:
        """Delete a stored fact. Returns True if a row was deleted."""
        conn = await self._get_conn()
        norm_key = key.strip().lower()
        async with self._lock:
            cursor = await conn.execute("DELETE FROM facts WHERE key = ?;", (norm_key,))
            await conn.commit()
            self._facts_cache = None
            return cursor.rowcount > 0

    async def log_turn(self, thread_id: str, role: str, content: str) -> None:
        """Append a conversation message to the audit/history log."""
        conn = await self._get_conn()
        async with self._lock:
            await conn.execute(
                """
                INSERT INTO conversation_logs (thread_id, role, content, created_at)
                VALUES (?, ?, ?, ?);
                """,
                (thread_id, role, content, _utc_now_iso()),
            )
            await conn.commit()

    async def get_recent_turns(self, thread_id: str, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent conversation turns in chronological order."""
        conn = await self._get_conn()
        async with self._lock:
            async with conn.execute(
                """
                SELECT role, content, created_at
                FROM conversation_logs
                WHERE thread_id = ?
                ORDER BY id DESC
                LIMIT ?;
                """,
                (thread_id, limit),
            ) as cursor:
                rows = [dict(r) for r in await cursor.fetchall()]
                rows.reverse()
                return rows
