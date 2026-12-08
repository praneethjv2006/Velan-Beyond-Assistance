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
from velan.tools.safety import HIGH_RISK_WEB_KEYWORDS

_MULTI_CLAUSE_MARKERS = re.compile(r"\b(?:and|then|also|afterwards|because|if)\b", re.IGNORECASE)
_FILE_EXT_RE = re.compile(
    r"\b[\w\-]+\.(?:py|js|ts|tsx|jsx|md|txt|json|yaml|yml|html|css|ps1|sh|java|cpp|c|h|rs|go|sql|xml|csv|env|toml|ini|log)\b",
    re.IGNORECASE,
)
_SCREEN_OPEN_SKIP_WORDS = frozenset(
    {"folder", "directory", "downloads", "documents", "desktop", "website", "site", "url", "browser", "app"}
)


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

    # 4. Find/open local folders or projects (e.g. "open Projects folder in a new VS Code window")
    m_find = re.fullmatch(
        r"(?:where\s+is|find|locate)\s+(?:the\s+|my\s+)?(.+?)(?:\s+(folder|project|directory|repo|file|path))?",
        lower,
    )
    if m_find and "find_path" in tool_map:
        q = m_find.group(1).strip()
        k_word = (m_find.group(2) or "").lower()
        if k_word or _FILE_EXT_RE.search(q):
            kind = "folder" if k_word in {"folder", "project", "directory", "repo"} else ("file" if (k_word == "file" or _FILE_EXT_RE.search(q)) else "any")
            if q and q not in {"my", "the"}:
                return str(await tool_map["find_path"].ainvoke({"query": q, "kind": kind}))

    m_open_folder = re.fullmatch(
        r"(?:open|launch)\s+(?:the\s+|my\s+)?(.+?)\s+(folder|project)(?:\s+in\s+(?:a\s+)?(?:(new)\s+)?(vs\s*code|vscode|visual studio code|explorer)(?:\s+window)?)?",
        lower,
    )
    if m_open_folder and "open_local_path" in tool_map and settings.auto_approve_moderate:
        q = m_open_folder.group(1).strip()
        app_raw = (m_open_folder.group(4) or "").strip()
        app = "vscode" if "code" in app_raw else ("explorer" if app_raw == "explorer" else "default")
        new_win = bool(m_open_folder.group(3)) or app == "vscode"
        return str(
            await tool_map["open_local_path"].ainvoke(
                {"query_or_path": q, "app": app, "kind": "folder", "new_window": new_win}
            )
        )

    # 5. Open known app alias, website shortcut, or visible file/screen item (<0.3s, 0 LLM calls)
    m_click = re.fullmatch(
        r"(?:(double)\s+click|click)(?:\s+on)?\s+(?:the\s+)?(.+)",
        lower,
    )
    if m_click and "screen_click" in tool_map and settings.auto_approve_moderate:
        is_double = bool(m_click.group(1))
        click_target = m_click.group(2).strip()
        if (
            click_target
            and not any(w in click_target.split() for w in ("mouse", "here", "there"))
            and not any(kw in click_target for kw in HIGH_RISK_WEB_KEYWORDS)
        ):
            return str(
                await tool_map["screen_click"].ainvoke(
                    {"label": click_target, "action": "double_click" if is_double else "click"}
                )
            )

    m_open = re.fullmatch(r"(?:open|launch|start)\s+(.+)", lower)
    if m_open and settings.auto_approve_moderate:
        target = m_open.group(1).strip()
        if target in WEBSITE_SHORTCUTS:
            return str(await tool_map["open_website"].ainvoke({"url_or_name": target}))
        if target in APP_ALIASES:
            return str(await tool_map["open_application"].ainvoke({"app_name": target}))
        words = set(target.split())
        if "screen_click" in tool_map and not (words & _SCREEN_OPEN_SKIP_WORDS):
            from velan.tools.screen_reader import _SCREEN_REGISTRY

            if (
                _FILE_EXT_RE.search(target)
                or target.endswith((" file", " tab", " link", " video", " folder"))
                or re.fullmatch(
                    r"(?:the\s+)?(?:first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th)\s+(?:video|file|tab|link)",
                    target,
                )
                or (_SCREEN_REGISTRY.is_fresh() and _SCREEN_REGISTRY.find_by_label(target) is not None)
            ):
                return str(await tool_map["screen_click"].ainvoke({"label": target, "action": "click"}))

    m_play_ord = re.fullmatch(
        r"play\s+(?:the\s+)?((?:first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th)\s+video)",
        lower,
    )
    if m_play_ord and "screen_click" in tool_map and settings.auto_approve_moderate:
        return str(await tool_map["screen_click"].ainvoke({"label": m_play_ord.group(1), "action": "click"}))

    # 5. YouTube playback (Google/online search goes through Agent -> Google AI Mode + web fallback)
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
