"""WhatsApp Desktop UI Automation messaging tool with SQLite contact lookup and deep UIA traversal."""

from __future__ import annotations

import asyncio
import os
import re
import time
from collections import deque
from typing import Iterable, Optional
from urllib.parse import quote

import psutil
import pyautogui
import uiautomation as auto
from langchain_core.tools import BaseTool, tool

from velan.memory.sqlite_store import SQLiteMemoryStore
from velan.tools.apps_web import wait_and_focus_window_sync
from velan.tools.desktop_control import _paste_text_preserving_clipboard


def _extract_phone_digits(recipient: str) -> Optional[str]:
    """Return normalized phone digits if recipient looks like a phone number."""
    stripped = recipient.strip()
    if any(ch.isalpha() for ch in stripped):
        return None
    digits = re.sub(r"\D", "", stripped)
    return digits if len(digits) >= 10 else None


async def _lookup_saved_contact_phone(
    sqlite_store: Optional[SQLiteMemoryStore],
    recipient: str,
) -> Optional[str]:
    """Look up a saved contact phone number in SQLite long-term memory by recipient name."""
    if sqlite_store is None:
        return None
    target = recipient.strip().lower()
    if not target:
        return None
    rows = await sqlite_store.search_facts(target, limit=10)
    for row in rows:
        key = str(row.get("key", "")).lower()
        val = str(row.get("value", ""))
        if target in key or key in target:
            digits = _extract_phone_digits(val)
            if digits is not None:
                return digits
    return None


def _whatsapp_pids() -> set[int]:
    pids: set[int] = set()
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pname = (proc.info.get("name") or "").lower()
            if "whatsapp" in pname:
                pids.add(int(proc.info["pid"]))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return pids


def _find_whatsapp_window(timeout_s: float = 6.0) -> Optional[auto.WindowControl]:
    """Wait for and return the actual WhatsApp Desktop window (verified by process ID)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        wa_pids = _whatsapp_pids()
        root = auto.GetRootControl()
        for child in root.GetChildren():
            try:
                name = (child.Name or "").lower()
                pid = child.ProcessId
                is_wa_proc = pid in wa_pids if wa_pids else ("whatsapp" in name)
                if is_wa_proc and (
                    "whatsapp" in name
                    or "applicationframewindow" in (child.ClassName or "").lower()
                    or "winui" in (child.ClassName or "").lower()
                    or pid in wa_pids
                ):
                    rect = child.BoundingRectangle
                    if rect and rect.width() > 200 and rect.height() > 200:
                        try:
                            child.SetActive()
                            child.SetFocus()
                        except Exception:
                            pass
                        return child
            except Exception:
                continue
        time.sleep(0.15)
    return None


def _walk_uia_descendants(
    root: auto.Control,
    max_depth: int = 28,
    max_nodes: int = 1600,
) -> list[tuple[int, auto.Control]]:
    """Breadth-first traversal up to max_depth (handles deep WebView2 WhatsApp.Root.exe trees)."""
    results: list[tuple[int, auto.Control]] = []
    queue: deque[tuple[int, auto.Control]] = deque([(0, root)])
    while queue and len(results) < max_nodes:
        depth, ctrl = queue.popleft()
        results.append((depth, ctrl))
        if depth >= max_depth:
            continue
        try:
            for ch in ctrl.GetChildren():
                queue.append((depth + 1, ch))
        except Exception:
            continue
    return results


def _is_login_screen(nodes: Iterable[tuple[int, auto.Control]]) -> bool:
    hints = ("link with phone number", "scan qr", "log in to whatsapp", "get started")
    for _, ctrl in nodes:
        try:
            name = (ctrl.Name or "").lower()
            if any(h in name for h in hints):
                return True
        except Exception:
            continue
    return False


def _click_rect_center(ctrl: auto.Control) -> bool:
    try:
        rect = ctrl.BoundingRectangle
        if rect and rect.width() > 4 and rect.height() > 4:
            cx = (rect.left + rect.right) // 2
            cy = (rect.top + rect.bottom) // 2
            auto.Click(cx, cy)
            return True
    except Exception:
        pass
    try:
        ctrl.Click(simulateMove=False)
        return True
    except Exception:
        return False


def _find_search_box(
    nodes: list[tuple[int, auto.Control]],
    win_rect: auto.Rect,
) -> Optional[auto.Control]:
    left_limit = win_rect.left + int(win_rect.width() * 0.45)
    for _, ctrl in nodes:
        try:
            ct = ctrl.ControlTypeName
            if ct not in ("EditControl", "DocumentControl"):
                continue
            name = (ctrl.Name or "").lower()
            aid = (ctrl.AutomationId or "").lower()
            rect = ctrl.BoundingRectangle
            if not rect or rect.width() <= 10 or rect.left > left_limit:
                continue
            if "search" in name or "search" in aid or "chat" in name:
                return ctrl
        except Exception:
            continue
    return None


def _find_matching_contact_control(
    nodes: list[tuple[int, auto.Control]],
    win_rect: auto.Rect,
    recipient: str,
) -> Optional[auto.Control]:
    """Find the best visible contact row/item in the left chat-list pane matching recipient."""
    target = recipient.strip().lower()
    left_limit = win_rect.left + int(win_rect.width() * 0.48)
    top_min = win_rect.top + 80  # skip window title bar / top search bar

    best_score = -1
    best_ctrl: Optional[auto.Control] = None

    for _, ctrl in nodes:
        try:
            ct = ctrl.ControlTypeName
            if ct in ("EditControl", "DocumentControl", "WindowControl"):
                continue
            name = (ctrl.Name or "").strip()
            if not name:
                continue
            low = name.lower()
            if target not in low:
                continue
            rect = ctrl.BoundingRectangle
            if not rect or rect.width() < 20 or rect.height() < 12:
                continue
            if rect.left > left_limit or rect.top < top_min:
                continue

            # Score: exact match > word-start match > substring; prefer row/button/listitem controls
            score = 1
            if low == target:
                score += 10
            elif low.startswith(target):
                score += 6
            elif re.search(rf"\b{re.escape(target)}\b", low):
                score += 4
            if ct in ("ListItemControl", "ButtonControl", "GroupControl"):
                score += 3
            if rect.height() >= 36:
                score += 2  # full contact row rather than tiny inner text span

            if score > best_score:
                best_score = score
                best_ctrl = ctrl
        except Exception:
            continue

    return best_ctrl


def _find_message_input(
    nodes: list[tuple[int, auto.Control]],
    win_rect: auto.Rect,
) -> Optional[auto.Control]:
    """Find the message composer EditControl/DocumentControl in the right chat pane."""
    right_min = win_rect.left + int(win_rect.width() * 0.30)
    bottom_min = win_rect.top + int(win_rect.height() * 0.55)

    fallback: Optional[auto.Control] = None
    for _, ctrl in nodes:
        try:
            ct = ctrl.ControlTypeName
            if ct not in ("EditControl", "DocumentControl"):
                continue
            rect = ctrl.BoundingRectangle
            if not rect or rect.width() < 40 or rect.left < right_min:
                continue
            name = (ctrl.Name or "").lower()
            aid = (ctrl.AutomationId or "").lower()
            if any(tok in name or tok in aid for tok in ("type a message", "message", "compose")):
                return ctrl
            if rect.top >= bottom_min:
                fallback = ctrl
        except Exception:
            continue
    return fallback


def _find_send_button(
    nodes: list[tuple[int, auto.Control]],
    win_rect: auto.Rect,
) -> Optional[auto.Control]:
    right_min = win_rect.left + int(win_rect.width() * 0.55)
    bottom_min = win_rect.top + int(win_rect.height() * 0.65)
    for _, ctrl in nodes:
        try:
            if ctrl.ControlTypeName != "ButtonControl":
                continue
            name = (ctrl.Name or "").lower()
            aid = (ctrl.AutomationId or "").lower()
            rect = ctrl.BoundingRectangle
            if not rect or rect.left < right_min or rect.top < bottom_min:
                continue
            if "send" in name or "send" in aid:
                return ctrl
        except Exception:
            continue
    return None


def _send_whatsapp_sync(
    recipient: str,
    message: str,
    send: bool,
    resolved_phone: Optional[str] = None,
) -> str:
    """Open WhatsApp Desktop, locate the recipient, draft the message, and optionally send it."""
    if not recipient.strip() or not message.strip():
        return "Both recipient and message are required."

    phone = resolved_phone or _extract_phone_digits(recipient)
    with auto.UIAutomationInitializerInThread():
        if phone is not None:
            uri = f"whatsapp://send?phone={phone}&text={quote(message)}"
            try:
                os.startfile(uri)  # type: ignore[attr-defined]
            except OSError as exc:
                return f"Could not launch WhatsApp URI: {exc}. Ensure WhatsApp Desktop is installed."

            wait_and_focus_window_sync("whatsapp", timeout_s=6.0)
            win = _find_whatsapp_window(timeout_s=5.0)
            if win is None:
                return "WhatsApp opened via link, but the window was not detected."

            nodes = _walk_uia_descendants(win, max_depth=16, max_nodes=800)
            if _is_login_screen(nodes):
                return "WhatsApp Desktop is not signed in. Please link your device first."

            time.sleep(0.7)
            if send:
                win_rect = win.BoundingRectangle
                send_btn = _find_send_button(nodes, win_rect) if win_rect else None
                if send_btn is not None:
                    _click_rect_center(send_btn)
                else:
                    pyautogui.press("enter")
                return f"Sent WhatsApp message to {recipient}."
            return f"Drafted WhatsApp message for {recipient} in the chat input box (not sent yet)."

        # Contact name flow
        focused = wait_and_focus_window_sync("whatsapp", timeout_s=0.4)
        if not focused:
            try:
                os.startfile("whatsapp:")  # type: ignore[attr-defined]
            except OSError as exc:
                return (
                    f"Could not launch WhatsApp Desktop ({exc}). "
                    "You can also use WhatsApp Web at https://web.whatsapp.com via browser tools."
                )
            wait_and_focus_window_sync("whatsapp", timeout_s=6.0)

        win = _find_whatsapp_window(timeout_s=5.0)
        if win is None:
            return "Launched WhatsApp, but its window did not appear in time."

        win_rect = win.BoundingRectangle
        if not win_rect:
            return "WhatsApp window bounding rectangle is unavailable."

        nodes = _walk_uia_descendants(win, max_depth=28, max_nodes=1600)
        if _is_login_screen(nodes):
            return "WhatsApp Desktop is not signed in. Please scan the QR / link your phone first."

        search_box = _find_search_box(nodes, win_rect)
        if search_box is not None:
            _click_rect_center(search_box)
        else:
            pyautogui.hotkey("ctrl", "f")

        time.sleep(0.15)
        pyautogui.hotkey("ctrl", "a")
        pyautogui.press("backspace")
        _paste_text_preserving_clipboard(recipient.strip())
        time.sleep(0.95)

        # Re-scan UIA tree after search results appear
        nodes_after = _walk_uia_descendants(win, max_depth=28, max_nodes=1600)
        contact_ctrl = _find_matching_contact_control(nodes_after, win_rect, recipient)
        if contact_ctrl is not None:
            _click_rect_center(contact_ctrl)
            time.sleep(0.45)
        else:
            return (
                f"Searched for '{recipient}' in WhatsApp Desktop, but could not verify a matching contact "
                "in the UI tree. You can save their phone number with remember_fact (e.g. 'Mom phone: +91...') "
                "or select the chat in WhatsApp."
            )

        chat_nodes = _walk_uia_descendants(win, max_depth=28, max_nodes=1600)
        msg_box = _find_message_input(chat_nodes, win_rect)
        if msg_box is not None:
            _click_rect_center(msg_box)
            time.sleep(0.1)

        _paste_text_preserving_clipboard(message)
        if send:
            send_btn = _find_send_button(chat_nodes, win_rect)
            if send_btn is not None:
                _click_rect_center(send_btn)
            else:
                pyautogui.press("enter")
            return f"Sent WhatsApp message to '{recipient}'."

        return f"Drafted WhatsApp message to '{recipient}' in the message box (not sent yet)."


def build_messaging_tools(sqlite_store: Optional[SQLiteMemoryStore] = None) -> list[BaseTool]:
    """Create messaging automation tools."""

    @tool
    async def send_whatsapp_message(
        recipient: str,
        message: str,
        send: bool = False,
    ) -> str:
        """Open WhatsApp Desktop, find recipient (saved contact name, SQLite contact, or phone number), and type message. Set send=True only if the user explicitly asked to send."""
        resolved_phone = await _lookup_saved_contact_phone(sqlite_store, recipient)
        return await asyncio.to_thread(_send_whatsapp_sync, recipient, message, send, resolved_phone)

    return [send_whatsapp_message]
