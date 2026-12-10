"""User-trained multi-step routine tools persisted in SQLite for zero-LLM fast-path replay."""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.tools import BaseTool, tool

from velan.config import VelanSettings
from velan.memory.sqlite_store import SQLiteMemoryStore, normalize_routine_trigger
from velan.tools.safety import PermissionLevel, evaluate_tool_call

_DISALLOWED_ROUTINE_TOOLS = frozenset({"save_routine", "list_routines", "delete_routine"})


def validate_routine_steps(
    steps: Any,
    tool_map: dict[str, BaseTool],
    settings: VelanSettings,
) -> tuple[list[dict[str, Any]], str | None]:
    """Validate and normalize routine steps against registered tools and safety policy.

    Returns (cleaned_steps, error_message_or_None).
    """
    if not isinstance(steps, list) or not steps:
        return [], "Routine must include at least one valid tool step."
    if len(steps) > 10:
        return [], "Routine supports at most 10 steps."

    cleaned: list[dict[str, Any]] = []
    for idx, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            return [], f"Step {idx} must be a dictionary with 'tool' and 'args'."
        tool_name = str(step.get("tool", "")).strip()
        args = step.get("args") or {}
        if not isinstance(args, dict):
            return [], f"Step {idx} ('{tool_name}') args must be a dictionary."
        if tool_name in _DISALLOWED_ROUTINE_TOOLS:
            return [], f"Tool '{tool_name}' cannot be nested inside a routine."
        if tool_name not in tool_map:
            return [], f"Unknown tool '{tool_name}' in step {idx}."

        decision = evaluate_tool_call(tool_name, args, settings)
        if decision.level == PermissionLevel.BLOCKED:
            return [], f"Step {idx} ({tool_name}) is blocked: {decision.reason}"
        if decision.requires_confirmation:
            return [], (
                f"Step {idx} ({tool_name}) requires confirmation ({decision.reason}), "
                "so it cannot run unattended in a fast-path routine."
            )
        cleaned.append({"tool": tool_name, "args": dict(args)})

    return cleaned, None


def build_routine_tools(
    sqlite_store: SQLiteMemoryStore,
    settings: VelanSettings,
    tool_map_getter: Callable[[], dict[str, BaseTool]],
) -> list[BaseTool]:
    """Create tools for saving, listing, and deleting user-trained multi-step routines."""

    @tool
    async def save_routine(trigger: str, steps: list[dict[str, Any]]) -> str:
        """Save a reusable multi-step fast-path routine in SQLite (0 LLM wait when triggered later).

        Args:
            trigger: Short voice/text phrase (e.g. 'study mode', 'coding setup').
            steps: List of {'tool': '<name>', 'args': {...}} dicts using tools like
                   open_local_path, open_application, open_website, search_youtube,
                   set_volume, media_control, write_in_app, or screen_click.
        """
        norm = normalize_routine_trigger(trigger)
        if not norm:
            return "Please provide a short trigger phrase for the routine."
        cleaned, err = validate_routine_steps(steps, tool_map_getter(), settings)
        if err:
            return f"Could not save routine '{norm}': {err}"
        saved_key = await sqlite_store.upsert_routine(norm, cleaned)
        names = " -> ".join(s["tool"] for s in cleaned)
        return f"Saved routine '{saved_key}' ({len(cleaned)} steps: {names}). Say '{saved_key}' anytime to run it instantly."

    @tool
    async def list_routines() -> str:
        """List all saved user-trained multi-step routines."""
        rows = await sqlite_store.list_routines()
        if not rows:
            return "No saved routines yet. Run a multi-step command and say 'save that as <name>', or teach one directly."
        lines = []
        for r in rows:
            step_names = " -> ".join(s.get("tool", "?") for s in (r.get("steps") or []))
            lines.append(f"- {r['trigger']}: {step_names} (used {r.get('use_count', 0)}x)")
        return "Saved routines:\n" + "\n".join(lines)

    @tool
    async def delete_routine(trigger: str) -> str:
        """Delete a saved routine by trigger phrase. Requires user confirmation."""
        deleted = await sqlite_store.delete_routine(trigger)
        if deleted:
            return f"Deleted routine '{normalize_routine_trigger(trigger)}'."
        return f"No saved routine found named '{trigger}'."

    return [save_routine, list_routines, delete_routine]
