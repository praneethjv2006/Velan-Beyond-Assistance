"""Zero-LLM fast-path dispatcher for unambiguous single-step voice commands.

Handles deterministic SAFE and auto-approved MODERATE commands in <50 ms without
waiting for LLM prefill, while leaving multi-step, conversational, or destructive
requests to the full LangGraph agent.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from langchain_core.tools import BaseTool

from velan.config import VelanSettings
from velan.tools.apps_web import APP_ALIASES, WEBSITE_SHORTCUTS

_MULTI_CLAUSE_MARKERS = re.compile(r"\b(?:and|then|also|afterwards|because|if)\b", re.IGNORECASE)


async def try_fast_path(
    text: str,
    tool_map: dict[str, BaseTool],
    settings: VelanSettings,
) -> str | None:
    """Return an immediate tool/system reply if text matches a safe unambiguous command, else None."""
    if not settings.fast_path_enabled:
        return None

    cleaned = text.strip().rstrip(".!?").strip()
    if not cleaned:
        return None
    lower = cleaned.lower()

    # Never shortcut multi-step commands or destructive verbs
    if _MULTI_CLAUSE_MARKERS.search(lower):
        return None
    if any(w in lower for w in ("close", "delete", "remove", "kill", "forget", "overwrite", "move", "rename")):
        return None

    # 1. Local time / date
    if re.fullmatch(r"(?:what(?:'s| is) the )?(?:current )?(?:time|time now)", lower) or lower in {
        "what time is it",
        "tell me the time",
    }:
        return f"It is {datetime.now().strftime('%I:%M %p').lstrip('0')}."

    if re.fullmatch(r"(?:what(?:'s| is) )?(?:today'?s |the )?date", lower) or lower in {
        "what day is it",
        "what is today",
    }:
        return f"Today is {datetime.now().strftime('%A, %B %d, %Y')}."

    # 2. Volume controls
    if lower in {"mute", "mute volume", "mute audio", "mute sound"}:
        return str(await tool_map["set_volume"].ainvoke({"action": "mute"}))
    if lower in {"unmute", "unmute volume", "unmute audio", "unmute sound"}:
        return str(await tool_map["set_volume"].ainvoke({"action": "unmute"}))
    if lower in {"volume up", "turn up the volume", "increase volume", "louder"}:
        return str(await tool_map["set_volume"].ainvoke({"action": "up", "level": 10}))
    if lower in {"volume down", "turn down the volume", "decrease volume", "quieter"}:
        return str(await tool_map["set_volume"].ainvoke({"action": "down", "level": 10}))
    if lower in {"what is the volume", "what's the volume", "get volume", "check volume"}:
        return str(await tool_map["get_volume"].ainvoke({}))

    m_vol = re.fullmatch(r"(?:set|change) (?:the )?volume (?:to )?(\d{1,3})%?", lower)
    if m_vol:
        lvl = max(0, min(100, int(m_vol.group(1))))
        return str(await tool_map["set_volume"].ainvoke({"action": "set", "level": lvl}))

    # 3. Media controls
    if lower in {"pause", "pause music", "pause video", "resume", "play pause"}:
        return str(await tool_map["media_control"].ainvoke({"action": "play_pause"}))
    if lower in {"next", "next song", "next track", "skip"}:
        return str(await tool_map["media_control"].ainvoke({"action": "next_track"}))
    if lower in {"previous", "previous song", "previous track", "go back"}:
        return str(await tool_map["media_control"].ainvoke({"action": "previous_track"}))

    # 4. Open known app alias or website shortcut
    m_open = re.fullmatch(r"(?:open|launch|start)\s+(.+)", lower)
    if m_open and settings.auto_approve_moderate:
        target = m_open.group(1).strip()
        if target in WEBSITE_SHORTCUTS:
            return str(await tool_map["open_website"].ainvoke({"url_or_name": target}))
        if target in APP_ALIASES:
            return str(await tool_map["open_application"].ainvoke({"app_name": target}))

    # 5. Google search / YouTube playback
    m_google = re.fullmatch(r"(?:search google for|google search|google)\s+(.+)", cleaned, flags=re.IGNORECASE)
    if m_google:
        return str(await tool_map["search_google"].ainvoke({"query": m_google.group(1).strip()}))

    m_yt_play = re.fullmatch(
        r"play\s+(.+?)\s+on\s+youtube", cleaned, flags=re.IGNORECASE
    )
    if m_yt_play:
        return str(
            await tool_map["search_youtube"].ainvoke(
                {"query": m_yt_play.group(1).strip(), "play_first": True}
            )
        )

    m_yt_search = re.fullmatch(
        r"search youtube for\s+(.+)", cleaned, flags=re.IGNORECASE
    )
    if m_yt_search:
        return str(
            await tool_map["search_youtube"].ainvoke(
                {"query": m_yt_search.group(1).strip(), "play_first": False}
            )
        )

    return None
