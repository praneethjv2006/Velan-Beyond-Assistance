"""Optional ChromaDB semantic memory store (disabled by default for 16 GB RAM)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Optional


class SemanticMemoryStore:
    """Lazy-loaded ChromaDB vector memory wrapper.

    When enabled=False or chromadb is not installed, all operations gracefully no-op
    so Velan stays lightweight on 16 GB RAM CPU systems.
    """

    def __init__(self, persist_dir: Path, enabled: bool = False) -> None:
        self.persist_dir = persist_dir
        self.enabled = enabled
        self._collection: Optional[Any] = None

    @property
    def is_available(self) -> bool:
        return self.enabled and self._collection is not None

    def _init_sync(self) -> None:
        if not self.enabled or self._collection is not None:
            return
        try:
            import chromadb  # type: ignore[import-not-found]
        except ImportError:
            self.enabled = False
            return

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = client.get_or_create_collection(name="velan_semantic_memory")

    async def initialize(self) -> None:
        """Initialize ChromaDB client lazily in a background thread."""
        if not self.enabled:
            return
        await asyncio.to_thread(self._init_sync)

    async def add_memory(
        self,
        doc_id: str,
        text: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Upsert a semantic memory document if enabled."""
        if not self.enabled:
            return False
        await self.initialize()
        if self._collection is None:
            return False

        def _upsert() -> None:
            assert self._collection is not None
            self._collection.upsert(
                ids=[doc_id],
                documents=[text],
                metadatas=[metadata or {}],
            )

        await asyncio.to_thread(_upsert)
        return True

    async def query_memory(self, query: str, n_results: int = 5) -> list[str]:
        """Retrieve top semantic memory snippets matching the query."""
        if not self.enabled:
            return []
        await self.initialize()
        if self._collection is None:
            return []

        def _query() -> list[str]:
            assert self._collection is not None
            count = self._collection.count()
            if count == 0:
                return []
            res = self._collection.query(query_texts=[query], n_results=min(n_results, count))
            docs = res.get("documents") or []
            return list(docs[0]) if docs else []

        return await asyncio.to_thread(_query)
