"""Long-term memory tools backed by SQLite (and optional ChromaDB)."""

from __future__ import annotations

from langchain_core.tools import BaseTool, tool

from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore


def build_memory_tools(
    sqlite_store: SQLiteMemoryStore,
    semantic_store: SemanticMemoryStore,
) -> list[BaseTool]:
    """Create tools for storing, recalling, and forgetting long-term user facts."""

    @tool
    async def remember_fact(key: str, value: str, category: str = "general") -> str:
        """Save a persistent long-term fact or user preference (e.g., key='favorite_music', value='lo-fi')."""
        await sqlite_store.upsert_fact(key=key, value=value, category=category)
        await semantic_store.add_memory(
            doc_id=f"fact:{key.strip().lower()}",
            text=f"{key}: {value} ({category})",
            metadata={"key": key.strip().lower(), "category": category},
        )
        return f"Saved to long-term memory: {key} = {value}."

    @tool
    async def recall_facts(query: str = "") -> str:
        """Search persistent long-term memory for user preferences or saved facts. Leave query empty to list recent facts."""
        rows = await sqlite_store.search_facts(query=query, limit=10)
        lines = [f"- {r['key']}: {r['value']} [{r['category']}]" for r in rows]

        if query.strip() and semantic_store.is_available:
            sem_hits = await semantic_store.query_memory(query=query, n_results=3)
            for hit in sem_hits:
                if hit not in "\n".join(lines):
                    lines.append(f"- [semantic] {hit}")

        if not lines:
            return "No matching long-term memories found."
        return "Recalled memories:\n" + "\n".join(lines)

    @tool
    async def forget_fact(key: str) -> str:
        """Delete a stored fact from long-term memory by its key. Requires user confirmation."""
        deleted = await sqlite_store.delete_fact(key)
        if deleted:
            return f"Forgot '{key}'."
        return f"No stored fact found with key '{key}'."

    return [remember_fact, recall_facts, forget_fact]
