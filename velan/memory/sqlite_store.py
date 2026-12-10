"""Async SQLite store with persistent connection pooling and in-memory fact cache."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Optional

import aiosqlite


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_routine_trigger(trigger: str) -> str:
    """Normalize a voice/text routine trigger phrase consistently."""
    cleaned = re.sub(r"[^\w\s\-']", " ", trigger.strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class SQLiteMemoryStore:
    """Async SQLite persistence for Velan long-term facts and session logs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[aiosqlite.Connection] = None
        self._lock = asyncio.Lock()
        self._facts_cache: Optional[list[dict[str, Any]]] = None
        self._routines_cache: Optional[dict[str, dict[str, Any]]] = None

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
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS routines (
                    trigger TEXT PRIMARY KEY,
                    steps_json TEXT NOT NULL,
                    use_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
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
            self._routines_cache = None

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

    async def _load_routines_cache(self) -> dict[str, dict[str, Any]]:
        if self._routines_cache is not None:
            return self._routines_cache
        conn = await self._get_conn()
        async with self._lock:
            if self._routines_cache is not None:
                return self._routines_cache
            async with conn.execute(
                "SELECT trigger, steps_json, use_count, created_at, updated_at FROM routines ORDER BY updated_at DESC;"
            ) as cursor:
                cache: dict[str, dict[str, Any]] = {}
                for row in await cursor.fetchall():
                    item = dict(row)
                    try:
                        item["steps"] = json.loads(item.pop("steps_json", "[]"))
                    except json.JSONDecodeError:
                        item["steps"] = []
                    cache[item["trigger"]] = item
                self._routines_cache = cache
                return self._routines_cache

    async def upsert_routine(self, trigger: str, steps: list[dict[str, Any]]) -> str:
        """Save or update a user-trained multi-step routine and return its normalized trigger."""
        norm = normalize_routine_trigger(trigger)
        if not norm:
            raise ValueError("Routine trigger cannot be empty.")
        if not steps:
            raise ValueError("Routine must contain at least one step.")

        now = _utc_now_iso()
        steps_json = json.dumps(steps, ensure_ascii=False)
        conn = await self._get_conn()
        async with self._lock:
            await conn.execute(
                """
                INSERT INTO routines (trigger, steps_json, use_count, created_at, updated_at)
                VALUES (?, ?, 0, ?, ?)
                ON CONFLICT(trigger) DO UPDATE SET
                    steps_json = excluded.steps_json,
                    updated_at = excluded.updated_at;
                """,
                (norm, steps_json, now, now),
            )
            await conn.commit()
            self._routines_cache = None
        return norm

    async def get_routine(self, trigger: str) -> dict[str, Any] | None:
        """Fetch a single routine by exact normalized trigger."""
        norm = normalize_routine_trigger(trigger)
        if not norm:
            return None
        cache = await self._load_routines_cache()
        item = cache.get(norm)
        return dict(item) if item is not None else None

    async def find_matching_routine(self, user_text: str) -> dict[str, Any] | None:
        """Match a user utterance against saved routines (exact or common verb prefix)."""
        norm = normalize_routine_trigger(user_text)
        if not norm:
            return None
        cache = await self._load_routines_cache()
        if not cache:
            return None

        candidates = [norm]
        stripped = re.sub(r"^(?:please|start|run|launch|enable|activate|do|execute)\s+", "", norm)
        if stripped and stripped != norm:
            candidates.append(stripped)
        if norm.endswith(" routine") or norm.endswith(" mode"):
            base = norm.rsplit(" ", 1)[0].strip()
            if base:
                candidates.append(base)

        for cand in candidates:
            if cand in cache:
                return dict(cache[cand])
            for verb in ("start", "run", "enable", "activate"):
                prefixed = f"{verb} {cand}"
                if prefixed in cache:
                    return dict(cache[prefixed])
        return None

    async def list_routines(self) -> list[dict[str, Any]]:
        """List all saved routines ordered by most recently updated."""
        cache = await self._load_routines_cache()
        return [dict(v) for v in cache.values()]

    async def increment_routine_use(self, trigger: str) -> None:
        """Increment execution counter for a replayed routine."""
        norm = normalize_routine_trigger(trigger)
        if not norm:
            return
        conn = await self._get_conn()
        async with self._lock:
            await conn.execute(
                "UPDATE routines SET use_count = use_count + 1, updated_at = ? WHERE trigger = ?;",
                (_utc_now_iso(), norm),
            )
            await conn.commit()
            if self._routines_cache and norm in self._routines_cache:
                self._routines_cache[norm]["use_count"] = int(self._routines_cache[norm].get("use_count", 0)) + 1

    async def delete_routine(self, trigger: str) -> bool:
        """Delete a saved routine by trigger. Returns True if deleted."""
        norm = normalize_routine_trigger(trigger)
        if not norm:
            return False
        conn = await self._get_conn()
        async with self._lock:
            cursor = await conn.execute("DELETE FROM routines WHERE trigger = ?;", (norm,))
            await conn.commit()
            self._routines_cache = None
            return cursor.rowcount > 0
