"""Safety policy, path/process guards, and tool permission classification."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from velan.config import VelanSettings


class PermissionLevel(str, Enum):
    """Tool execution permission tier."""

    SAFE = "safe"
    MODERATE = "moderate"
    DESTRUCTIVE = "destructive"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class SafetyDecision:
    """Result of evaluating a proposed tool call against safety rules."""

    level: PermissionLevel
    requires_confirmation: bool
    reason: str
    confirmation_prompt: str = ""


# Base permission level per tool name; dynamic arguments may escalate a call.
TOOL_PERMISSION_TIERS: dict[str, PermissionLevel] = {
    # Read-only / safe tools
    "get_system_info": PermissionLevel.SAFE,
    "find_path": PermissionLevel.SAFE,
    "list_directory": PermissionLevel.SAFE,
    "read_text_file": PermissionLevel.SAFE,
    "get_volume": PermissionLevel.SAFE,
    "list_windows": PermissionLevel.SAFE,
    "get_mouse_position": PermissionLevel.SAFE,
    "recall_facts": PermissionLevel.SAFE,
    "list_routines": PermissionLevel.SAFE,
    "open_website": PermissionLevel.SAFE,
    "search_google": PermissionLevel.SAFE,
    "search_youtube": PermissionLevel.SAFE,
    "web_find_official_site": PermissionLevel.SAFE,
    "google_ai_search": PermissionLevel.SAFE,
    "google_ai_followup": PermissionLevel.SAFE,
    "browser_inspect_page": PermissionLevel.SAFE,
    "read_screen": PermissionLevel.SAFE,
    # Moderate state changes (generally reversible)
    "open_application": PermissionLevel.MODERATE,
    "open_local_path": PermissionLevel.MODERATE,
    "browser_open_url": PermissionLevel.MODERATE,
    "browser_interact": PermissionLevel.MODERATE,
    "set_volume": PermissionLevel.MODERATE,
    "media_control": PermissionLevel.MODERATE,
    "window_control": PermissionLevel.MODERATE,
    "keyboard_action": PermissionLevel.MODERATE,
    "write_in_app": PermissionLevel.MODERATE,
    "screen_click": PermissionLevel.MODERATE,
    "send_whatsapp_message": PermissionLevel.MODERATE,
    "mouse_action": PermissionLevel.MODERATE,
    "create_folder": PermissionLevel.MODERATE,
    "write_text_file": PermissionLevel.MODERATE,
    "move_or_rename_path": PermissionLevel.MODERATE,
    "remember_fact": PermissionLevel.MODERATE,
    "save_routine": PermissionLevel.MODERATE,
    # Destructive / high-impact tools (require explicit user confirmation)
    "close_application": PermissionLevel.DESTRUCTIVE,
    "delete_to_recycle_bin": PermissionLevel.DESTRUCTIVE,
    "forget_fact": PermissionLevel.DESTRUCTIVE,
    "delete_routine": PermissionLevel.DESTRUCTIVE,
}

DANGEROUS_HOTKEYS: set[tuple[str, ...]] = {
    ("alt", "f4"),
    ("ctrl", "alt", "del"),
    ("ctrl", "alt", "delete"),
    ("win", "r"),
    ("ctrl", "shift", "esc"),
}

HIGH_RISK_WEB_KEYWORDS: tuple[str, ...] = (
    "pay now",
    "make payment",
    "proceed to pay",
    "complete payment",
    "place order",
    "confirm booking",
    "confirm order",
    "submit payment",
    "checkout",
    "buy now",
    "delete account",
)


def resolve_user_path(raw_path: str) -> Path:
    """Resolve user-friendly shortcuts and environment paths cleanly."""
    cleaned = raw_path.strip().strip('"').strip("'")
    home = Path.home()
    shortcuts = {
        "desktop": home / "Desktop",
        "documents": home / "Documents",
        "downloads": home / "Downloads",
        "music": home / "Music",
        "pictures": home / "Pictures",
        "videos": home / "Videos",
        "home": home,
    }
    lowered = cleaned.lower()
    if lowered in shortcuts:
        return shortcuts[lowered].resolve()
    for prefix, base in shortcuts.items():
        token = f"{prefix}/"
        token_win = f"{prefix}\\"
        if lowered.startswith(token) or lowered.startswith(token_win):
            rest = cleaned[len(prefix) + 1 :]
            return (base / rest).resolve()
    return Path(cleaned).expanduser().resolve()


def is_protected_path(path: Path, settings: VelanSettings) -> bool:
    """Return True if path resides inside a protected Windows system folder or drive root."""
    resolved = path.resolve()
    # Prevent deleting/modifying drive roots like C:\ or D:\ directly
    if resolved == resolved.anchor or str(resolved) == resolved.anchor:
        return True
    norm = str(resolved).lower().rstrip("\\")
    for protected in settings.protected_paths:
        p_norm = str(Path(protected)).lower().rstrip("\\")
        if norm == p_norm or norm.startswith(p_norm + "\\"):
            return True
    return False


def is_protected_process(process_name: str, settings: VelanSettings) -> bool:
    """Return True if process is a critical Windows or Velan runtime process."""
    name = process_name.strip().lower()
    if not name.endswith(".exe"):
        candidates = {name, f"{name}.exe"}
    else:
        candidates = {name}
    protected_set = {p.lower() for p in settings.protected_processes}
    return bool(candidates & protected_set)


def validate_http_url(raw_url: str) -> str:
    """Ensure URL uses only http or https schemes."""
    candidate = raw_url.strip()
    if "://" not in candidate:
        candidate = f"https://{candidate}"
    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Blocked or invalid URL scheme: {raw_url!r}")
    return candidate


def evaluate_tool_call(
    tool_name: str,
    args: dict[str, Any],
    settings: VelanSettings,
    browser_element_label: str = "",
) -> SafetyDecision:
    """Evaluate permission tier and confirmation requirement for a tool invocation."""
    base_tier = TOOL_PERMISSION_TIERS.get(tool_name, PermissionLevel.DESTRUCTIVE)

    if tool_name == "send_whatsapp_message":
        recipient = str(args.get("recipient", "the recipient"))
        message = str(args.get("message", ""))
        will_send = bool(args.get("send", False))
        if will_send:
            preview = message[:60] + ("..." if len(message) > 60 else "")
            return SafetyDecision(
                level=PermissionLevel.DESTRUCTIVE,
                requires_confirmation=settings.require_confirmation_for_destructive,
                reason="Sending a live WhatsApp message to another person is an external action.",
                confirmation_prompt=f"Should I send the WhatsApp message '{preview}' to {recipient}?",
            )

    if tool_name == "browser_open_url":
        try:
            validate_http_url(str(args.get("url", "")))
        except ValueError as exc:
            return SafetyDecision(
                level=PermissionLevel.BLOCKED,
                requires_confirmation=False,
                reason=str(exc),
            )

    if tool_name in {"browser_interact", "screen_click"}:
        act = str(args.get("action", "click")).lower()
        label_lower = (browser_element_label or str(args.get("label", ""))).lower()
        if act in {"click", "double_click"} and any(kw in label_lower for kw in HIGH_RISK_WEB_KEYWORDS):
            display_label = browser_element_label or str(args.get("label", "this button"))
            return SafetyDecision(
                level=PermissionLevel.DESTRUCTIVE,
                requires_confirmation=settings.require_confirmation_for_destructive,
                reason="Clicking a payment, checkout, or final booking button requires user confirmation.",
                confirmation_prompt=f"I am about to click {display_label}. Should I proceed?",
            )

    if tool_name == "close_application":
        app = str(args.get("app_name", ""))
        if is_protected_process(app, settings):
            return SafetyDecision(
                level=PermissionLevel.BLOCKED,
                requires_confirmation=False,
                reason=f"Closing protected system process '{app}' is blocked.",
            )
        return SafetyDecision(
            level=PermissionLevel.DESTRUCTIVE,
            requires_confirmation=settings.require_confirmation_for_destructive,
            reason="Terminating a running application may lose unsaved work.",
            confirmation_prompt=f"Are you sure you want me to close {app}?",
        )

    if tool_name == "delete_to_recycle_bin":
        raw_path = str(args.get("path", ""))
        try:
            target = resolve_user_path(raw_path)
        except Exception:
            target = Path(raw_path)
        if is_protected_path(target, settings):
            return SafetyDecision(
                level=PermissionLevel.BLOCKED,
                requires_confirmation=False,
                reason=f"Deleting protected path '{target}' is blocked.",
            )
        return SafetyDecision(
            level=PermissionLevel.DESTRUCTIVE,
            requires_confirmation=settings.require_confirmation_for_destructive,
            reason="Deleting files or folders modifies user data.",
            confirmation_prompt=f"Are you sure you want to move {target.name or target} to the Recycle Bin?",
        )

    if tool_name == "write_text_file":
        raw_path = str(args.get("path", ""))
        overwrite = bool(args.get("overwrite", False))
        target = resolve_user_path(raw_path)
        if is_protected_path(target, settings):
            return SafetyDecision(
                level=PermissionLevel.BLOCKED,
                requires_confirmation=False,
                reason=f"Writing inside protected path '{target}' is blocked.",
            )
        if overwrite and target.exists():
            return SafetyDecision(
                level=PermissionLevel.DESTRUCTIVE,
                requires_confirmation=settings.require_confirmation_for_destructive,
                reason="Overwriting an existing file destroys its previous contents.",
                confirmation_prompt=f"File {target.name} already exists. Should I overwrite it?",
            )

    if tool_name == "move_or_rename_path":
        src = resolve_user_path(str(args.get("source", "")))
        dst = resolve_user_path(str(args.get("destination", "")))
        if is_protected_path(src, settings) or is_protected_path(dst, settings):
            return SafetyDecision(
                level=PermissionLevel.BLOCKED,
                requires_confirmation=False,
                reason="Moving to or from a protected system path is blocked.",
            )
        if dst.exists():
            return SafetyDecision(
                level=PermissionLevel.DESTRUCTIVE,
                requires_confirmation=settings.require_confirmation_for_destructive,
                reason="Destination path already exists.",
                confirmation_prompt=f"Destination {dst.name} already exists. Should I proceed?",
            )

    if tool_name == "window_control" and str(args.get("action", "")).lower() == "close":
        title = str(args.get("title_query", "the window"))
        return SafetyDecision(
            level=PermissionLevel.DESTRUCTIVE,
            requires_confirmation=settings.require_confirmation_for_destructive,
            reason="Closing a window may discard unsaved changes.",
            confirmation_prompt=f"Are you sure you want me to close the window matching '{title}'?",
        )

    if tool_name == "keyboard_action" and str(args.get("action", "")).lower() == "hotkey":
        keys_raw = str(args.get("text_or_keys", "")).lower()
        combo = tuple(k.strip() for k in keys_raw.replace("-", "+").split("+") if k.strip())
        if combo in DANGEROUS_HOTKEYS:
            return SafetyDecision(
                level=PermissionLevel.DESTRUCTIVE,
                requires_confirmation=settings.require_confirmation_for_destructive,
                reason=f"Hotkey '{'+'.join(combo)}' is high-impact.",
                confirmation_prompt=f"Should I press the hotkey {' + '.join(combo)}?",
            )

    if tool_name == "forget_fact":
        key = str(args.get("key", ""))
        return SafetyDecision(
            level=PermissionLevel.DESTRUCTIVE,
            requires_confirmation=settings.require_confirmation_for_destructive,
            reason="Removing stored long-term memory.",
            confirmation_prompt=f"Are you sure you want me to forget '{key}'?",
        )

    if tool_name == "delete_routine":
        trig = str(args.get("trigger", ""))
        return SafetyDecision(
            level=PermissionLevel.DESTRUCTIVE,
            requires_confirmation=settings.require_confirmation_for_destructive,
            reason="Deleting a saved user routine.",
            confirmation_prompt=f"Are you sure you want me to delete the routine '{trig}'?",
        )

    if base_tier == PermissionLevel.DESTRUCTIVE:
        return SafetyDecision(
            level=PermissionLevel.DESTRUCTIVE,
            requires_confirmation=settings.require_confirmation_for_destructive,
            reason=f"Tool '{tool_name}' is marked destructive.",
            confirmation_prompt=f"Should I run {tool_name}?",
        )

    if base_tier == PermissionLevel.MODERATE:
        return SafetyDecision(
            level=PermissionLevel.MODERATE,
            requires_confirmation=not settings.auto_approve_moderate,
            reason=f"Tool '{tool_name}' performs a reversible state change.",
            confirmation_prompt=f"Should I run {tool_name}?",
        )

    return SafetyDecision(
        level=PermissionLevel.SAFE,
        requires_confirmation=False,
        reason="Safe read-only or non-destructive action.",
    )
