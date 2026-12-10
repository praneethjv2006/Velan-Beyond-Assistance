"""Assembles Velan tools and provides intent-scoped tool routing to minimize CPU prefill tokens."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.tools import BaseTool

from velan.config import VelanSettings
from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore
from velan.tools.apps_web import build_apps_web_tools
from velan.tools.browser_agent import BrowserSessionManager, build_browser_tools
from velan.tools.desktop_control import build_desktop_tools
from velan.tools.files_system import build_files_system_tools
from velan.tools.memory_tools import build_memory_tools
from velan.tools.messaging import WhatsAppSessionManager, build_messaging_tools
from velan.tools.routine_tools import build_routine_tools
from velan.tools.screen_reader import build_screen_reader_tools

BROWSER_TOOL_NAMES = {
    "google_ai_search",
    "google_ai_followup",
    "web_find_official_site",
    "browser_open_url",
    "browser_inspect_page",
    "browser_interact",
}

_APPS_WEB_RE = re.compile(
    r"\b(open|launch|start|run|website|site|url|youtube|google|search|play|watch|listen|song|video|app|application|program|chrome|edge|notepad|wordpad|sticky notes|whatsapp|calculator|spotify|vscode|explorer)\b|\.com\b|\.in\b|\.org\b|https?://",
    re.IGNORECASE,
)
_BROWSER_RE = re.compile(
    r"\b(website|site|web|browse|browser|navigate|filter|filters|location|city|date|book|booking|ticket|tickets|movie|movies|showtime|showtimes|seat|seats|flight|hotel|train|bus|shop|shopping|price|compare|buy|order|form|fill|select|choose|click|page|link|bookmyshow|bookmyshoe|amazon|flipkart|irctc|makemytrip|zomato|swiggy)\b|\.com\b|\.in\b|\.org\b|https?://",
    re.IGNORECASE,
)
_ONLINE_SEARCH_RE = re.compile(
    r"\b(search|look up|lookup|find out|online|internet|google|ai mode|latest|current|today'?s|weather|forecast|news|score|scores|price|cost|release date|who is|who won|when is|when did|schedule|live|trending)\b",
    re.IGNORECASE,
)
_SYSTEM_RE = re.compile(
    r"\b(system info|system status|cpu|ram usage|my ram|memory usage|free memory|disk|storage|battery|uptime|what time|current time|what date|today'?s date)\b",
    re.IGNORECASE,
)
_MEMORY_RE = re.compile(
    r"\b(remember|save that|note that|store that|recall|memories|my preference|forget|erase|my favorite|my name is|i prefer|i like|i live|contact|phone|number)\b",
    re.IGNORECASE,
)
_DISK_PATH_RE = re.compile(
    r"\b(desktop|documents|downloads|delete|trash|recycle|move|rename|create folder|make folder|list directory|in folder)\b|[a-z]:[/\\]|\\\\",
    re.IGNORECASE,
)
_FILE_QUESTION_RE = re.compile(
    r"\b(about|summarize|summary|explain|describe|purpose|overview|contents?|what(?:'s| is) inside|tell me about|what does .* do|how does .* work|meaning|read)\b",
    re.IGNORECASE,
)
_FILE_RE = re.compile(
    r"\b(file|files|folder|folders|dir|directory|directories|desktop|documents|downloads|read|write|save|create|make|move|rename|delete|remove|trash|recycle|clean|list)\b",
    re.IGNORECASE,
)
_DESKTOP_RE = re.compile(
    r"\b(volume|sound|audio|mute|unmute|louder|quieter|music|song|track|pause|resume|stop|window|windows|minimize|maximize|restore|focus|type|typing|write|writing|append|draft|paste|press|key|keys|hotkey|shortcut|mouse|click|scroll|cursor|notepad|wordpad|sticky notes)\b",
    re.IGNORECASE,
)
_MESSAGING_RE = re.compile(
    r"\b(whatsapp|message|msg|text|chat|dm|send)\b",
    re.IGNORECASE,
)
_SCREEN_RE = re.compile(
    r"\b(screen|screenshot|snapshot|displaying|displayed|showing|visible|on my display|on my computer|what (?:can|do) you see|what i (?:can )?see|current(?:ly)? open(?:ed)?|opened files?|opened folders?|folders? (?:are|is) open(?:ed)?|files? (?:are|is) open(?:ed)?|open folders?|open tabs?|current window|active window|current tab|youtube tab|vscode|vs code|this error|this code|this article|this file|this function|this line|that file|that video|that icon|first video|second video|third video|what am i looking at|look at|read screen|click on|click the|open file|open the file|open that|open it|click that|click it|icons?|sidebar|explorer|terminal|meaning of)\b",
    re.IGNORECASE,
)
_FILENAME_RE = re.compile(
    r"\b[\w\-]+\.(?:py|js|ts|tsx|jsx|md|txt|json|yaml|yml|html|css|ps1|sh|java|cpp|c|h|rs|go|sql|xml|csv|env|toml|ini|log)\b",
    re.IGNORECASE,
)
_PROJECT_FIND_RE = re.compile(
    r"\b(where is|find (?:the |my )?(?:folder|project|file|path|location)|locate|search (?:my )?(?:pc|computer|drive|disk|folders?|files?)|location of|new vs\s*code|new vscode|projects? folder)\b|\bopen\s+(?:the\s+|my\s+)?[\w\- ]+?\s+(?:folder|project)\b",
    re.IGNORECASE,
)
_EXPLICIT_SCREEN_VISUAL_RE = re.compile(
    r"\b(screen|screenshot|snapshot|displaying|visible|what (?:can|do) you see|what i (?:can )?see|what am i looking at)\b",
    re.IGNORECASE,
)
_CLOSE_RE = re.compile(r"\b(close|quit|exit|kill|terminate|stop|shut)\b", re.IGNORECASE)
_FORGET_RE = re.compile(r"\b(forget|erase|remove|delete)\b", re.IGNORECASE)
_ROUTINE_RE = re.compile(
    r"\b(routine|routines|macro|macros|shortcut|shortcuts|save that as|save this as|when i say|teach you)\b",
    re.IGNORECASE,
)


@dataclass
class ToolBundle:
    """Holds assembled LangChain tools alongside stateful tool managers."""

    tools: list[BaseTool]
    browser_manager: BrowserSessionManager
    whatsapp_manager: WhatsAppSessionManager


def build_tool_bundle(
    settings: VelanSettings,
    sqlite_store: SQLiteMemoryStore,
    semantic_store: SemanticMemoryStore,
) -> ToolBundle:
    """Create all tools and stateful managers."""
    browser_tools, browser_manager = build_browser_tools(settings, sqlite_store=sqlite_store)
    messaging_tools, whatsapp_manager = build_messaging_tools(
        sqlite_store,
        frequent_contacts=settings.frequent_whatsapp_contacts,
    )
    tools_by_name: dict[str, BaseTool] = {}
    tools = [
        *build_apps_web_tools(settings),
        *browser_tools,
        *build_desktop_tools(),
        *build_files_system_tools(settings, sqlite_store=sqlite_store),
        *build_memory_tools(sqlite_store, semantic_store),
        *messaging_tools,
        *build_screen_reader_tools(settings),
    ]
    tools.extend(build_routine_tools(sqlite_store, settings, lambda: tools_by_name))
    tools_by_name.update({t.name: t for t in tools})
    return ToolBundle(tools=tools, browser_manager=browser_manager, whatsapp_manager=whatsapp_manager)


def build_all_tools(
    settings: VelanSettings,
    sqlite_store: SQLiteMemoryStore,
    semantic_store: SemanticMemoryStore,
) -> list[BaseTool]:
    """Return the complete ordered list of Velan tools."""
    return build_tool_bundle(settings, sqlite_store, semantic_store).tools


def select_tools_for_messages(
    messages: Sequence[AnyMessage],
    all_tools: Sequence[BaseTool],
) -> list[BaseTool]:
    """Select only the relevant tool subset (or 0 tools for pure conversation).

    Cutting unused tool schemas reduces CPU prompt prefill from ~15s down to ~1s on casual turns.
    """
    recent_text_parts: list[str] = []
    active_tool_names: set[str] = set()

    for msg in messages[-4:]:
        if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
            recent_text_parts.append(msg.content)
        elif isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                active_tool_names.add(tc["name"])

    combined = " ".join(recent_text_parts)
    allowed = set(active_tool_names)

    file_question_intent = bool(
        (_FILENAME_RE.search(combined) or re.search(r"\b(file|files)\b", combined, re.IGNORECASE))
        and _FILE_QUESTION_RE.search(combined)
    )
    project_find_intent = bool(_PROJECT_FIND_RE.search(combined))
    explicit_screen = bool(_EXPLICIT_SCREEN_VISUAL_RE.search(combined))
    active_screen_ref = bool(
        re.search(r"\b(this file|this code|current(?:ly)? open(?:ed)?|opened file|on (?:my )?screen|visible)\b", combined, re.IGNORECASE)
    )
    screen_intent = (
        (not project_find_intent or explicit_screen)
        and (not file_question_intent or active_screen_ref or explicit_screen)
    ) and bool(
        _SCREEN_RE.search(combined)
        or _FILENAME_RE.search(combined)
        or (active_tool_names & {"read_screen", "screen_click"})
    )

    if _APPS_WEB_RE.search(combined) and not screen_intent and not project_find_intent and not file_question_intent:
        allowed.update({"open_application", "open_website", "search_google", "search_youtube"})
    if project_find_intent:
        allowed.update({"find_path", "open_local_path", "list_directory"})
    if file_question_intent:
        allowed.update({"read_text_file", "find_path"})
        if re.search(r"\bopen\b", combined, re.IGNORECASE):
            allowed.add("open_local_path")
    if _BROWSER_RE.search(combined) or bool(active_tool_names & BROWSER_TOOL_NAMES):
        allowed.update(BROWSER_TOOL_NAMES)
    elif _ONLINE_SEARCH_RE.search(combined):
        # Bind only search/AI Mode tools (not interactive DOM click/inspect) to minimize LLM prefill tokens
        allowed.update({"google_ai_search", "google_ai_followup", "web_find_official_site", "browser_open_url"})
    if _SYSTEM_RE.search(combined):
        allowed.add("get_system_info")
    if _MEMORY_RE.search(combined):
        allowed.update({"remember_fact", "recall_facts"})
    if _FILE_RE.search(combined) and ((not screen_intent and not file_question_intent) or _DISK_PATH_RE.search(combined)):
        allowed.update(
            {
                "find_path",
                "open_local_path",
                "list_directory",
                "read_text_file",
                "create_folder",
                "write_text_file",
                "move_or_rename_path",
                "delete_to_recycle_bin",
            }
        )
    if _DESKTOP_RE.search(combined):
        allowed.update(
            {
                "get_volume",
                "set_volume",
                "media_control",
                "list_windows",
                "window_control",
                "keyboard_action",
                "write_in_app",
                "mouse_action",
            }
        )
    if _MESSAGING_RE.search(combined):
        allowed.update({"send_whatsapp_message", "open_application"})
    if screen_intent:
        allowed.update({"read_screen", "screen_click"})
    if _CLOSE_RE.search(combined):
        allowed.update({"close_application", "window_control"})
    if _FORGET_RE.search(combined):
        allowed.add("forget_fact")
    if _ROUTINE_RE.search(combined):
        allowed.update({"save_routine", "list_routines"})
        if _FORGET_RE.search(combined):
            allowed.add("delete_routine")

    if not allowed:
        return []
    return [t for t in all_tools if t.name in allowed]
