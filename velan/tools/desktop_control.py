"""Windows desktop automation: keyboard, mouse, master audio volume, media keys, windows, and app writing."""

from __future__ import annotations

import asyncio
import time
from contextlib import contextmanager
from typing import Iterator, Literal, Optional

import comtypes
import pyautogui
import pygetwindow as gw
import pyperclip
import uiautomation as auto
from langchain_core.tools import BaseTool, tool
from pycaw.pycaw import AudioUtilities

from velan.agent.execution import sync_checkpoint_if_active
from velan.tools.apps_web import _launch_app_sync, wait_and_focus_window_sync

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.02


@contextmanager
def _com_context() -> Iterator[None]:
    """Initialize COM on worker threads before touching pycaw/CoreAudio."""
    comtypes.CoInitialize()
    try:
        yield
    finally:
        comtypes.CoUninitialize()


def _paste_text_preserving_clipboard(text: str) -> None:
    """Paste text reliably via Ctrl+V (handles newlines and Unicode) while preserving prior clipboard."""
    try:
        previous = pyperclip.paste()
    except Exception:
        previous = None
    pyperclip.copy(text)
    time.sleep(0.03)
    pyautogui.hotkey("ctrl", "v")
    time.sleep(0.05)
    if previous is not None:
        try:
            pyperclip.copy(previous)
        except Exception:
            pass


def _get_volume_sync() -> str:
    with _com_context():
        ep = AudioUtilities.GetSpeakers().EndpointVolume
        pct = round(ep.GetMasterVolumeLevelScalar() * 100)
        muted = bool(ep.GetMute())
        state = "muted" if muted else "unmuted"
        return f"System volume is {pct}% ({state})."


def _set_volume_sync(action: str, level: int) -> str:
    with _com_context():
        ep = AudioUtilities.GetSpeakers().EndpointVolume
        current = round(ep.GetMasterVolumeLevelScalar() * 100)
        act = action.lower().strip()

        if act == "mute":
            ep.SetMute(1, None)
            return "System volume muted."
        if act == "unmute":
            ep.SetMute(0, None)
            return f"System volume unmuted at {current}%."
        if act == "up":
            target = min(100, current + max(1, min(50, level if level != 50 else 10)))
            ep.SetMasterVolumeLevelScalar(target / 100.0, None)
            ep.SetMute(0, None)
            return f"Volume increased to {target}%."
        if act == "down":
            target = max(0, current - max(1, min(50, level if level != 50 else 10)))
            ep.SetMasterVolumeLevelScalar(target / 100.0, None)
            return f"Volume decreased to {target}%."
        if act == "set":
            target = max(0, min(100, level))
            ep.SetMasterVolumeLevelScalar(target / 100.0, None)
            if target > 0:
                ep.SetMute(0, None)
            return f"Volume set to {target}%."
        return f"Unsupported volume action '{action}'."


def _list_windows_sync() -> str:
    titles = [w.title.strip() for w in gw.getAllWindows() if w.title and w.title.strip()]
    unique = list(dict.fromkeys(titles))[:25]
    if not unique:
        return "No visible windows found."
    return "Open windows:\n" + "\n".join(f"- {t}" for t in unique)


def _window_control_sync(action: str, title_query: str) -> str:
    q = title_query.strip().lower()
    matches = [w for w in gw.getAllWindows() if w.title and q in w.title.lower()]
    if not matches:
        return f"No open window found matching '{title_query}'."

    win = matches[0]
    act = action.lower().strip()
    if act == "focus":
        if win.isMinimized:
            win.restore()
        win.activate()
        return f"Focused window '{win.title}'."
    if act == "minimize":
        win.minimize()
        return f"Minimized window '{win.title}'."
    if act == "maximize":
        win.maximize()
        return f"Maximized window '{win.title}'."
    if act == "restore":
        win.restore()
        return f"Restored window '{win.title}'."
    if act == "close":
        title = win.title
        win.close()
        return f"Closed window '{title}'."
    return f"Unsupported window action '{action}'."


def _keyboard_action_sync(action: str, text_or_keys: str) -> str:
    act = action.lower().strip()
    if act == "type_text":
        if text_or_keys.isascii() and "\n" not in text_or_keys and len(text_or_keys) <= 60:
            pyautogui.write(text_or_keys, interval=0.01)
        else:
            _paste_text_preserving_clipboard(text_or_keys)
        return "Typed the requested text."
    if act == "press_key":
        pyautogui.press(text_or_keys.strip().lower())
        return f"Pressed key '{text_or_keys}'."
    if act == "hotkey":
        keys = [k.strip().lower() for k in text_or_keys.replace("-", "+").split("+") if k.strip()]
        if not keys:
            return "No keys provided for hotkey."
        pyautogui.hotkey(*keys)
        return f"Pressed hotkey {'+'.join(keys)}."
    return f"Unsupported keyboard action '{action}'."


def _get_editor_trailing_info_uia(window_title: str) -> tuple[Optional[bool], bool]:
    """Inspect UIA Document/Edit text to check (has_text, ends_with_newline)."""
    try:
        with auto.UIAutomationInitializerInThread():
            win = auto.WindowControl(searchDepth=1, SubName=window_title[:30])
            if not win.Exists(0.6, 0.1):
                return None, False
            for ctrl in (win.DocumentControl(searchDepth=8), win.EditControl(searchDepth=8)):
                if not ctrl.Exists(0.3, 0.05):
                    continue
                try:
                    tp = ctrl.GetTextPattern()
                    if tp is not None:
                        content = tp.DocumentRange.GetText(-1)
                        if content is not None:
                            return bool(len(content) > 0), content.endswith(("\n", "\r"))
                except Exception:
                    pass
                try:
                    vp = ctrl.GetValuePattern()
                    if vp is not None:
                        content = vp.Value or ""
                        return bool(len(content) > 0), content.endswith(("\n", "\r"))
                except Exception:
                    pass
    except Exception:
        pass
    return None, False


def compute_append_text(
    existing_has_text: Optional[bool],
    ends_with_newline: bool,
    new_text: str,
    continuing_existing: bool,
) -> str:
    """Add a clean leading newline only when appending to non-empty existing content."""
    if not continuing_existing or not new_text:
        return new_text
    if new_text.startswith(("\n", "\r")):
        return new_text
    if existing_has_text is False:
        return new_text
    if ends_with_newline:
        return new_text
    return "\n" + new_text


def _focus_editor_control_uia(window_title: str) -> None:
    """Try focusing an editable Document/Edit control inside the target window via UIA."""
    try:
        with auto.UIAutomationInitializerInThread():
            win = auto.WindowControl(searchDepth=1, SubName=window_title[:30])
            if not win.Exists(0.8, 0.1):
                return
            win.SetFocus()
            is_vscode = "visual studio code" in window_title.lower() or " - code" in window_title.lower()
            if is_vscode:
                # Focus main editor group via Ctrl+1 rather than clicking Explorer/Search boxes
                pyautogui.hotkey("ctrl", "1")
                time.sleep(0.05)
                return
            doc = win.DocumentControl(searchDepth=8)
            if doc.Exists(0.4, 0.1):
                doc.Click(simulateMove=False)
                return
            edit = win.EditControl(searchDepth=8)
            if edit.Exists(0.4, 0.1):
                edit.Click(simulateMove=False)
    except Exception:
        pass


def _write_in_app_sync(
    app_name: str,
    text: str,
    press_enter: bool,
    new_document: bool = False,
) -> str:
    """Reuse an open app window (or open it the first time / when new_document=True) and append at the end."""
    sync_checkpoint_if_active()
    target_app = app_name.strip()
    if target_app.lower() in {"this file", "current file", "opened file", "current", "editor", "active window"}:
        active_win = gw.getActiveWindow()
        focused = active_win.title.strip() if active_win and active_win.title else None
        if not focused:
            target_app = "Visual Studio Code"
            focused = wait_and_focus_window_sync(target_app, timeout_s=0.35)
    else:
        focused = wait_and_focus_window_sync(target_app, timeout_s=0.35)
    was_already_open = focused is not None

    if not was_already_open:
        sync_checkpoint_if_active()
        launch_msg = _launch_app_sync(target_app, wait_focus=False)
        if launch_msg.startswith("Could not find"):
            return launch_msg
        focused = wait_and_focus_window_sync(target_app, timeout_s=5.0)
        if not focused:
            return f"Opened {target_app}, but its window did not become ready in time to type."
    elif new_document:
        sync_checkpoint_if_active()
        time.sleep(0.1)
        pyautogui.hotkey("ctrl", "n")
        time.sleep(0.25)

    sync_checkpoint_if_active()
    time.sleep(0.12)
    _focus_editor_control_uia(focused)

    continuing_existing = was_already_open and not new_document
    is_vscode = "visual studio code" in focused.lower() or focused.lower().endswith(" - code")
    if continuing_existing:
        # Always jump to the end of the opened file before appending
        pyautogui.hotkey("ctrl", "end")
        time.sleep(0.05)
        if is_vscode:
            payload = text if text.startswith(("\n", "\r")) else ("\n" + text)
        else:
            has_text, ends_nl = _get_editor_trailing_info_uia(focused)
            payload = compute_append_text(has_text, ends_nl, text, continuing_existing=True)
    else:
        payload = text

    sync_checkpoint_if_active()
    _paste_text_preserving_clipboard(payload)
    if press_enter:
        sync_checkpoint_if_active()
        pyautogui.press("enter")

    action_word = "Appended" if continuing_existing else "Wrote"
    return f"{action_word} {len(text)} character(s) in '{focused}'."


def _mouse_action_sync(
    action: str,
    x: Optional[int],
    y: Optional[int],
    scroll_amount: int,
) -> str:
    act = action.lower().strip()
    if act == "get_position":
        pos = pyautogui.position()
        return f"Mouse cursor is at x={pos.x}, y={pos.y}."

    screen_w, screen_h = pyautogui.size()
    if x is not None and y is not None:
        if not (0 <= x < screen_w and 0 <= y < screen_h):
            return f"Coordinates ({x}, {y}) are outside screen bounds ({screen_w}x{screen_h})."

    if act == "move":
        if x is None or y is None:
            return "Coordinates x and y are required for move."
        pyautogui.moveTo(x, y, duration=0.08)
        return f"Moved mouse to ({x}, {y})."
    if act == "click":
        pyautogui.click(x=x, y=y)
        return "Clicked mouse."
    if act == "double_click":
        pyautogui.doubleClick(x=x, y=y)
        return "Double-clicked mouse."
    if act == "right_click":
        pyautogui.rightClick(x=x, y=y)
        return "Right-clicked mouse."
    if act == "scroll":
        pyautogui.scroll(scroll_amount or -300, x=x, y=y)
        return f"Scrolled by {scroll_amount or -300}."
    return f"Unsupported mouse action '{action}'."


def build_desktop_tools() -> list[BaseTool]:
    """Create Windows desktop control tools."""

    @tool
    async def get_volume() -> str:
        """Get the current Windows master speaker volume percentage and mute state."""
        return await asyncio.to_thread(_get_volume_sync)

    @tool
    async def set_volume(
        action: Literal["set", "up", "down", "mute", "unmute"],
        level: int = 50,
    ) -> str:
        """Control Windows master audio volume. For 'set', level is 0-100. For 'up'/'down', level is step size."""
        return await asyncio.to_thread(_set_volume_sync, action, level)

    @tool
    async def media_control(
        action: Literal["play_pause", "next_track", "previous_track", "stop"],
    ) -> str:
        """Send Windows media playback keys (play_pause, next_track, previous_track, or stop)."""
        key_map = {
            "play_pause": "playpause",
            "next_track": "nexttrack",
            "previous_track": "prevtrack",
            "stop": "stop",
        }
        key = key_map[action]
        await asyncio.to_thread(pyautogui.press, key)
        return f"Sent media command '{action}'."

    @tool
    async def list_windows() -> str:
        """List currently open visible desktop window titles."""
        return await asyncio.to_thread(_list_windows_sync)

    @tool
    async def window_control(
        action: Literal["focus", "minimize", "maximize", "restore", "close"],
        title_query: str,
    ) -> str:
        """Control an open desktop window matching title_query. 'close' requires confirmation."""
        return await asyncio.to_thread(_window_control_sync, action, title_query)

    @tool
    async def keyboard_action(
        action: Literal["type_text", "press_key", "hotkey"],
        text_or_keys: str,
    ) -> str:
        """Type text into the currently focused window, press a key, or press a hotkey (e.g. 'ctrl+c')."""
        return await asyncio.to_thread(_keyboard_action_sync, action, text_or_keys)

    @tool
    async def write_in_app(
        app_name: str,
        text: str,
        press_enter: bool = False,
        new_document: bool = False,
    ) -> str:
        """Write text in an app (e.g. Notepad). Reuses an already-open window and appends at the end; set new_document=True only if asked to open a new file/tab/window."""
        return await asyncio.to_thread(_write_in_app_sync, app_name, text, press_enter, new_document)

    @tool
    async def mouse_action(
        action: Literal["get_position", "move", "click", "double_click", "right_click", "scroll"],
        x: Optional[int] = None,
        y: Optional[int] = None,
        scroll_amount: int = 0,
    ) -> str:
        """Inspect or control the mouse cursor (move, click, double_click, right_click, scroll)."""
        return await asyncio.to_thread(_mouse_action_sync, action, x, y, scroll_amount)

    return [
        get_volume,
        set_volume,
        media_control,
        list_windows,
        window_control,
        keyboard_action,
        write_in_app,
        mouse_action,
    ]
