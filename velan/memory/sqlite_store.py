"""Async SQLite store with persistent connection pooling and in-memory fact cache."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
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


def normalize_cache_query(query: str) -> str:
    """Normalize a path or URL lookup query for consistent cache keys."""
    return re.sub(r"\s+", " ", query.strip().lower())


def _normalize_cache_kind(kind: str) -> str:
    norm = (kind or "any").strip().lower() or "any"
    if norm == "folder":
        return "dir"
    return norm


def _path_cache_key(query: str, kind: str = "any") -> str:
    return f"{_normalize_cache_kind(kind)}::{normalize_cache_query(query)}"


def _url_cache_key(site_name: str, task_context: str = "") -> str:
    return f"{normalize_cache_query(site_name)}::{normalize_cache_query(task_context)}"


class SQLiteMemoryStore:
    """Async SQLite persistence for Velan long-term facts and session logs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[aiosqlite.Connection] = None
        self._lock = asyncio.Lock()
        self._facts_cache: Optional[list[dict[str, Any]]] = None
        self._routines_cache: Optional[dict[str, dict[str, Any]]] = None
        self._path_cache: Optional[dict[str, dict[str, Any]]] = None
        self._url_cache: Optional[dict[str, dict[str, Any]]] = None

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
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS path_cache (
                    cache_key TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    resolved_path TEXT NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                );
                """
            )
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS verified_url_cache (
                    cache_key TEXT PRIMARY KEY,
                    site_name TEXT NOT NULL,
                    task_context TEXT NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    base_domain TEXT NOT NULL,
                    snippet TEXT NOT NULL,
                    score REAL NOT NULL,
                    notes_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS calendar_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_date TEXT NOT NULL,
                    title TEXT NOT NULL,
                    event_time TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_calendar_date ON calendar_events(event_date, event_time, id);"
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
            self._path_cache = None
            self._url_cache = None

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

    async def _load_path_cache(self) -> dict[str, dict[str, Any]]:
        if self._path_cache is not None:
            return self._path_cache
        conn = await self._get_conn()
        async with self._lock:
            if self._path_cache is not None:
                return self._path_cache
            async with conn.execute(
                "SELECT cache_key, query, kind, resolved_path, hit_count, updated_at FROM path_cache;"
            ) as cursor:
                rows = await cursor.fetchall()
            loaded: dict[str, dict[str, Any]] = {}
            for row in rows:
                loaded[row["cache_key"]] = dict(row)
            self._path_cache = loaded
            return loaded

    async def get_cached_path(self, query: str, kind: str = "any") -> Optional[Path]:
        """Return a live cached local Path for a query, auto-invalidating missing targets."""
        norm_q = normalize_cache_query(query)
        if not norm_q:
            return None
        norm_kind = _normalize_cache_kind(kind)
        cache = await self._load_path_cache()

        probe_kinds = [norm_kind]
        if norm_kind == "any":
            probe_kinds.extend(["dir", "file"])
        elif norm_kind in {"dir", "file"}:
            probe_kinds.append("any")

        for k in probe_kinds:
            key = f"{k}::{norm_q}"
            entry = cache.get(key)
            if entry is None:
                continue
            candidate = Path(entry["resolved_path"])
            if not candidate.exists():
                await self.invalidate_cached_paths(path=candidate)
                continue
            if norm_kind == "dir" and not candidate.is_dir():
                continue
            if norm_kind == "file" and not candidate.is_file():
                continue
            return candidate
        return None

    async def upsert_cached_path(
        self, query: str, resolved_path: Path | str, kind: str = "any"
    ) -> None:
        """Persist a resolved folder/file path for a lookup query."""
        norm_q = normalize_cache_query(query)
        if not norm_q:
            return
        norm_kind = _normalize_cache_kind(kind)
        key = f"{norm_kind}::{norm_q}"
        path_str = str(Path(resolved_path))
        now = _utc_now_iso()
        conn = await self._get_conn()
        async with self._lock:
            await conn.execute(
                """
                INSERT INTO path_cache (cache_key, query, kind, resolved_path, hit_count, updated_at)
                VALUES (?, ?, ?, ?, 1, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    query = excluded.query,
                    kind = excluded.kind,
                    resolved_path = excluded.resolved_path,
                    hit_count = path_cache.hit_count + 1,
                    updated_at = excluded.updated_at;
                """,
                (key, norm_q, norm_kind, path_str, now),
            )
            await conn.commit()
            if self._path_cache is not None:
                prev_hits = int(self._path_cache.get(key, {}).get("hit_count", 0))
                self._path_cache[key] = {
                    "cache_key": key,
                    "query": norm_q,
                    "kind": norm_kind,
                    "resolved_path": path_str,
                    "hit_count": prev_hits + 1,
                    "updated_at": now,
                }

    async def invalidate_cached_paths(
        self, path: Path | str | None = None, query: str | None = None
    ) -> int:
        """Remove stale cached path entries matching a moved/deleted path or query."""
        cache = await self._load_path_cache()
        keys_to_delete: list[str] = []

        target_norm = (
            os.path.normcase(os.path.abspath(str(path))) if path is not None else None
        )
        target_prefix = (
            target_norm.rstrip("\\/") + os.sep if target_norm is not None else None
        )
        norm_q = normalize_cache_query(query) if query else None

        for key, entry in cache.items():
            if target_norm is not None:
                entry_norm = os.path.normcase(os.path.abspath(entry["resolved_path"]))
                if entry_norm == target_norm or (
                    target_prefix is not None and entry_norm.startswith(target_prefix)
                ):
                    keys_to_delete.append(key)
                    continue
            if norm_q is not None and entry.get("query") == norm_q:
                keys_to_delete.append(key)

        if not keys_to_delete:
            return 0

        conn = await self._get_conn()
        async with self._lock:
            placeholders = ",".join("?" for _ in keys_to_delete)
            cursor = await conn.execute(
                f"DELETE FROM path_cache WHERE cache_key IN ({placeholders});",
                tuple(keys_to_delete),
            )
            await conn.commit()
            if self._path_cache is not None:
                for key in keys_to_delete:
                    self._path_cache.pop(key, None)
            return cursor.rowcount

    async def _load_url_cache(self) -> dict[str, dict[str, Any]]:
        if self._url_cache is not None:
            return self._url_cache
        conn = await self._get_conn()
        async with self._lock:
            if self._url_cache is not None:
                return self._url_cache
            async with conn.execute(
                """
                SELECT cache_key, site_name, task_context, title, url, domain,
                       base_domain, snippet, score, notes_json, updated_at
                FROM verified_url_cache;
                """
            ) as cursor:
                rows = await cursor.fetchall()
            loaded: dict[str, dict[str, Any]] = {}
            for row in rows:
                item = dict(row)
                try:
                    item["notes"] = json.loads(item.pop("notes_json", "[]"))
                except Exception:
                    item["notes"] = []
                loaded[item["cache_key"]] = item
            self._url_cache = loaded
            return loaded

    async def get_cached_official_site(
        self,
        site_name: str,
        task_context: str = "",
        max_age_seconds: int = 7 * 86400,
    ) -> dict[str, Any] | None:
        """Return a cached verified official site result if still within TTL."""
        norm_site = normalize_cache_query(site_name)
        if not norm_site:
            return None
        key = _url_cache_key(norm_site, task_context)
        cache = await self._load_url_cache()
        entry = cache.get(key)
        if entry is None:
            return None

        try:
            updated_at = datetime.fromisoformat(entry["updated_at"])
            if updated_at.tzinfo is None:
                updated_at = updated_at.replace(tzinfo=timezone.utc)
            expired = (datetime.now(timezone.utc) - updated_at) > timedelta(
                seconds=max_age_seconds
            )
        except Exception:
            expired = True

        if expired:
            conn = await self._get_conn()
            async with self._lock:
                await conn.execute(
                    "DELETE FROM verified_url_cache WHERE cache_key = ?;", (key,)
                )
                await conn.commit()
                if self._url_cache is not None:
                    self._url_cache.pop(key, None)
            return None

        return dict(entry)

    async def upsert_cached_official_site(
        self,
        site_name: str,
        task_context: str,
        *,
        title: str,
        url: str,
        domain: str,
        base_domain: str,
        snippet: str,
        score: float,
        notes: list[str],
    ) -> None:
        """Persist a verified official website URL for repeat lookups."""
        norm_site = normalize_cache_query(site_name)
        if not norm_site or not url:
            return
        norm_ctx = normalize_cache_query(task_context)
        key = _url_cache_key(norm_site, norm_ctx)
        now = _utc_now_iso()
        notes_json = json.dumps(list(notes), ensure_ascii=False)
        conn = await self._get_conn()
        async with self._lock:
            await conn.execute(
                """
                INSERT INTO verified_url_cache (
                    cache_key, site_name, task_context, title, url, domain,
                    base_domain, snippet, score, notes_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    title = excluded.title,
                    url = excluded.url,
                    domain = excluded.domain,
                    base_domain = excluded.base_domain,
                    snippet = excluded.snippet,
                    score = excluded.score,
                    notes_json = excluded.notes_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    key,
                    norm_site,
                    norm_ctx,
                    title,
                    url,
                    domain,
                    base_domain,
                    snippet,
                    float(score),
                    notes_json,
                    now,
                ),
            )
            await conn.commit()
            if self._url_cache is not None:
                self._url_cache[key] = {
                    "cache_key": key,
                    "site_name": norm_site,
                    "task_context": norm_ctx,
                    "title": title,
                    "url": url,
                    "domain": domain,
                    "base_domain": base_domain,
                    "snippet": snippet,
                    "score": float(score),
                    "notes": list(notes),
                    "updated_at": now,
                }

    async def list_calendar_events(self, month_prefix: str = "") -> list[dict[str, Any]]:
        """List saved calendar events optionally filtered by 'YYYY-MM' prefix or 'YYYY-MM-DD'."""
        conn = await self._get_conn()
        prefix = (month_prefix or "").strip()
        async with self._lock:
            if prefix:
                sql = """
                    SELECT id, event_date, title, event_time, notes, created_at, updated_at
                    FROM calendar_events
                    WHERE event_date LIKE ?
                    ORDER BY event_date ASC, event_time ASC, id ASC;
                """
                params: tuple[Any, ...] = (f"{prefix}%",)
            else:
                sql = """
                    SELECT id, event_date, title, event_time, notes, created_at, updated_at
                    FROM calendar_events
                    ORDER BY event_date ASC, event_time ASC, id ASC;
                """
                params = ()
            async with conn.execute(sql, params) as cursor:
                return [dict(r) for r in await cursor.fetchall()]

    async def upsert_calendar_event(
        self,
        event_date: str,
        title: str,
        event_time: str = "",
        notes: str = "",
        event_id: Optional[int] = None,
    ) -> dict[str, Any]:
        """Insert a new calendar event or update an existing one by id."""
        clean_date = (event_date or "").strip()
        clean_title = (title or "").strip()
        clean_time = (event_time or "").strip()
        clean_notes = (notes or "").strip()
        if not clean_date or not clean_title:
            raise ValueError("Both event_date and title are required.")

        now = _utc_now_iso()
        conn = await self._get_conn()
        async with self._lock:
            if event_id is not None:
                await conn.execute(
                    """
                    UPDATE calendar_events
                    SET event_date = ?, title = ?, event_time = ?, notes = ?, updated_at = ?
                    WHERE id = ?;
                    """,
                    (clean_date, clean_title, clean_time, clean_notes, now, int(event_id)),
                )
                await conn.commit()
                target_id = int(event_id)
            else:
                cursor = await conn.execute(
                    """
                    INSERT INTO calendar_events (event_date, title, event_time, notes, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (clean_date, clean_title, clean_time, clean_notes, now, now),
                )
                await conn.commit()
                target_id = int(cursor.lastrowid)

            async with conn.execute(
                """
                SELECT id, event_date, title, event_time, notes, created_at, updated_at
                FROM calendar_events
                WHERE id = ?;
                """,
                (target_id,),
            ) as cursor:
                row = await cursor.fetchone()
                if row is not None:
                    return dict(row)
        return {
            "id": target_id,
            "event_date": clean_date,
            "title": clean_title,
            "event_time": clean_time,
            "notes": clean_notes,
            "created_at": now,
            "updated_at": now,
        }

    async def delete_calendar_event(self, event_id: int) -> bool:
        """Delete a saved calendar event by id. Returns True if deleted."""
        conn = await self._get_conn()
        async with self._lock:
            cursor = await conn.execute("DELETE FROM calendar_events WHERE id = ?;", (int(event_id),))
            await conn.commit()
            return cursor.rowcount > 0
