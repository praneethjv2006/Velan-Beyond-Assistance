"""Application launching/closing, website opening, Google search, and YouTube playback."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import time
import webbrowser
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib.parse import quote_plus

import httpx
import psutil
import pyautogui
import pygetwindow as gw
import win32process
from langchain_core.tools import BaseTool, tool

from velan.agent.execution import sync_checkpoint_if_active
from velan.config import VelanSettings
from velan.tools.safety import is_protected_process, validate_http_url

APP_ALIASES: dict[str, list[str]] = {
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "calc": ["calc.exe"],
    "paint": ["mspaint.exe"],
    "mspaint": ["mspaint.exe"],
    "explorer": ["explorer.exe"],
    "file explorer": ["explorer.exe"],
    "cmd": ["cmd.exe"],
    "command prompt": ["cmd.exe"],
    "powershell": ["powershell.exe"],
    "terminal": ["wt.exe", "powershell.exe"],
    "windows terminal": ["wt.exe"],
    "task manager": ["taskmgr.exe"],
    "settings": ["ms-settings:"],
    "chrome": ["chrome.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe"],
    "google chrome": ["chrome.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe"],
    "edge": ["msedge.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"],
    "microsoft edge": ["msedge.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"],
    "firefox": ["firefox.exe", r"C:\Program Files\Mozilla Firefox\firefox.exe"],
    "vscode": ["code.cmd", "Code.exe"],
    "vs code": ["code.cmd", "Code.exe"],
    "visual studio code": ["code.cmd", "Code.exe"],
    "spotify": ["Spotify.exe", "spotify:"],
    "whatsapp": ["whatsapp:"],
    "sticky notes": ["ms-stickynotes:"],
    "wordpad": ["wordpad.exe"],
    "vlc": ["vlc.exe", r"C:\Program Files\VideoLAN\VLC\vlc.exe"],
    "word": ["WINWORD.EXE"],
    "excel": ["EXCEL.EXE"],
    "powerpoint": ["POWERPNT.EXE"],
}

WEBSITE_SHORTCUTS: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "wikipedia": "https://www.wikipedia.org",
    "reddit": "https://www.reddit.com",
    "maps": "https://maps.google.com",
}


_SHORTCUT_CACHE: dict[str, Path] | None = None


def _get_shortcut_index() -> dict[str, Path]:
    """Build and cache Start Menu .lnk index once to avoid repeated disk walks."""
    global _SHORTCUT_CACHE
    if _SHORTCUT_CACHE is not None:
        return _SHORTCUT_CACHE
    index: dict[str, Path] = {}
    roots = [
        Path(os.environ.get("ProgramData", r"C:\ProgramData"))
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs",
        Path(os.environ.get("AppData", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
    ]
    for root in roots:
        if not root.exists():
            continue
        for lnk in root.rglob("*.lnk"):
            index.setdefault(lnk.stem.lower(), lnk)
    _SHORTCUT_CACHE = index
    return index


def _find_start_menu_shortcut(app_name: str) -> Path | None:
    """Look up a matching Start Menu .lnk shortcut from the cached index."""
    target = app_name.strip().lower()
    index = _get_shortcut_index()
    if target in index:
        return index[target]
    for stem, lnk in index.items():
        if target in stem:
            return lnk
    return None


def _matching_process_pids(app_name: str) -> set[int]:
    """Return PIDs of running processes matching app_name or its APP_ALIASES executables."""
    target = app_name.strip().lower().removesuffix(".exe")
    alias_stems = {
        Path(c).stem.lower()
        for c in APP_ALIASES.get(target, [])
        if not c.endswith(":")
    }
    tokens = {target} | alias_stems
    if target == "whatsapp":
        tokens.add("whatsapp.root")

    pids: set[int] = set()
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            stem = (proc.info.get("name") or "").lower().removesuffix(".exe")
            if stem in tokens or (len(target) >= 4 and target in stem):
                pids.add(int(proc.info["pid"]))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return pids


def wait_and_focus_window_sync(
    app_name: str,
    timeout_s: float = 2.5,
) -> str | None:
    """Poll briefly for a window matching app_name (preferring process match) and focus it."""
    target = app_name.strip().lower()
    alias_tokens = {target}
    if target in {"vscode", "vs code", "visual studio code"}:
        alias_tokens.add("visual studio code")
    elif target in {"chrome", "google chrome"}:
        alias_tokens.add("chrome")
    elif target in {"edge", "microsoft edge"}:
        alias_tokens.add("edge")
    elif target == "calc":
        alias_tokens.add("calculator")

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        sync_checkpoint_if_active()
        target_pids = _matching_process_pids(app_name)
        best_win = None
        best_title = None

        for win in gw.getAllWindows():
            title = (win.title or "").strip()
            if not title:
                continue
            win_pid = None
            try:
                hwnd = getattr(win, "_hWnd", None)
                if hwnd:
                    _, win_pid = win32process.GetWindowThreadProcessId(hwnd)
            except Exception:
                win_pid = None

            if target_pids and win_pid in target_pids:
                best_win = win
                best_title = title
                break
            if not target_pids and any(tok in title.lower() for tok in alias_tokens):
                best_win = win
                best_title = title
                break

        if best_win is not None and best_title:
            try:
                if best_win.isMinimized:
                    best_win.restore()
                best_win.activate()
            except Exception:
                pass
            return best_title
        time.sleep(0.08)
    return None


def _launch_app_sync(app_name: str, wait_focus: bool = True) -> str:
    sync_checkpoint_if_active()
    if wait_focus:
        existing = wait_and_focus_window_sync(app_name, timeout_s=0.2)
        if existing:
            return f"Focused already-open '{existing}'."

    key = app_name.strip().lower()
    candidates: Iterable[str] = APP_ALIASES.get(key, [app_name.strip()])

    launched = False
    opened_label = app_name
    for candidate in candidates:
        if candidate.endswith(":"):
            os.startfile(candidate)  # type: ignore[attr-defined]
            launched = True
            break
        found = shutil.which(candidate)
        if found:
            subprocess.Popen([found], shell=False)
            launched = True
            break
        path_obj = Path(candidate)
        if path_obj.exists():
            subprocess.Popen([str(path_obj)], shell=False)
            launched = True
            break

    if not launched:
        shortcut = _find_start_menu_shortcut(app_name)
        if shortcut is not None:
            os.startfile(str(shortcut))  # type: ignore[attr-defined]
            opened_label = shortcut.stem
            launched = True

    if not launched:
        return f"Could not find application '{app_name}'."

    if wait_focus:
        focused = wait_and_focus_window_sync(app_name, timeout_s=2.5)
        if focused:
            return f"Opened and focused '{focused}'."
    return f"Opened {opened_label}."


def _close_app_sync(app_name: str, settings: VelanSettings) -> str:
    if is_protected_process(app_name, settings):
        return f"Blocked: '{app_name}' is a protected system process."

    target = app_name.strip().lower().removesuffix(".exe")
    alias_exes = {
        Path(c).stem.lower()
        for c in APP_ALIASES.get(target, [])
        if not c.endswith(":")
    }
    match_tokens = {target} | alias_exes

    terminated: list[int] = []
    procs_to_wait: list[psutil.Process] = []
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pname = (proc.info.get("name") or "").lower()
            pstem = pname.removesuffix(".exe")
            if is_protected_process(pname, settings):
                continue
            if pstem in match_tokens or target in pstem:
                proc.terminate()
                terminated.append(proc.pid)
                procs_to_wait.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if not terminated:
        return f"No running process found matching '{app_name}'."

    psutil.wait_procs(procs_to_wait, timeout=3)
    return f"Closed {len(terminated)} process(es) matching '{app_name}'."


_LAST_YOUTUBE_STATE: dict[str, Any] = {
    "active": False,
    "last_query": "",
}

_YT_CHROME_SKIP_WORDS = frozenset(
    {
        "search",
        "home",
        "shorts",
        "subscriptions",
        "library",
        "you",
        "history",
        "youtube",
        "play",
        "pause",
        "mute",
        "skip",
        "next",
        "previous",
        "fullscreen",
        "settings",
        "sign in",
    }
)


def is_youtube_session_active() -> bool:
    """Return True if Velan previously opened YouTube or the active window is YouTube."""
    if _LAST_YOUTUBE_STATE.get("active"):
        return True
    try:
        active = gw.getActiveWindow()
        if active and "youtube" in (active.title or "").lower():
            return True
    except Exception:
        pass
    return False


def _find_youtube_window_sync() -> Any | None:
    """Locate an open browser window showing YouTube."""
    try:
        active = gw.getActiveWindow()
        if active and "youtube" in (active.title or "").lower():
            return active
        for win in gw.getAllWindows():
            if "youtube" in (win.title or "").lower():
                return win
    except Exception:
        pass
    return None


def _navigate_same_youtube_tab_sync(target_url: str) -> bool:
    """Focus the existing YouTube browser window and navigate the same active tab via Ctrl+L."""
    win = _find_youtube_window_sync()
    if win is None:
        return False
    sync_checkpoint_if_active()
    try:
        if getattr(win, "isMinimized", False):
            win.restore()
        win.activate()
    except Exception:
        pass
    time.sleep(0.08)

    from velan.tools.desktop_control import _paste_text_preserving_clipboard

    pyautogui.hotkey("ctrl", "l")
    time.sleep(0.06)
    _paste_text_preserving_clipboard(target_url)
    pyautogui.press("enter")
    return True


async def _try_click_youtube_recommendation(query: str, settings: VelanSettings) -> Optional[str]:
    """If a matching video/recommendation is already visible on the active YouTube page, click it directly."""
    win = await asyncio.to_thread(_find_youtube_window_sync)
    if win is None:
        return None
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) >= 2]
    if not words:
        return None

    try:
        await asyncio.to_thread(lambda: (win.restore() if getattr(win, "isMinimized", False) else None, win.activate()))
        await asyncio.sleep(0.08)
        from velan.tools.screen_reader import click_screen_element, extract_screen_snapshot

        snapshot = await extract_screen_snapshot(settings)
    except Exception:
        return None

    if "youtube" not in (snapshot.window_title or "").lower():
        return None

    best_el = None
    best_score = 0.0
    for el in snapshot.elements:
        lbl = (el.label or "").strip()
        lbl_low = lbl.lower()
        if not lbl or lbl_low in _YT_CHROME_SKIP_WORDS or len(lbl_low) < 4:
            continue
        lbl_words = set(re.findall(r"[a-z0-9]+", lbl_low))
        hits = sum(1 for w in words if w in lbl_words or w in lbl_low)
        ratio = hits / len(words)
        if ratio >= 0.8 and ratio > best_score:
            best_score = ratio
            best_el = el

    if best_el is None:
        return None

    res = await click_screen_element(settings, element_id=best_el.element_id, action="click")
    if res.startswith("Clicked "):
        _LAST_YOUTUBE_STATE["active"] = True
        _LAST_YOUTUBE_STATE["last_query"] = query
        return f"Clicked recommendation '{best_el.label}' in the current YouTube page."
    return None


async def _find_first_youtube_video_url(query: str) -> str | None:
    search_url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
    try:
        async with httpx.AsyncClient(timeout=4.0, follow_redirects=True) as client:
            resp = await client.get(
                search_url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            )
            if resp.status_code == 200:
                match = re.search(r'"videoId":"([a-zA-Z0-9_-]{11})"', resp.text)
                if match:
                    vid = match.group(1)
                    return f"https://www.youtube.com/watch?v={vid}&autoplay=1"
    except Exception:
        return None
    return None


def build_apps_web_tools(settings: VelanSettings) -> list[BaseTool]:
    """Create application and web automation tools bound to settings."""

    @tool
    async def open_application(app_name: str) -> str:
        """Open a Windows application by name (e.g., notepad, calculator, chrome, edge, vscode, spotify, explorer)."""
        return await asyncio.to_thread(_launch_app_sync, app_name)

    @tool
    async def close_application(app_name: str) -> str:
        """Close a running Windows application by name. Requires confirmation before terminating."""
        return await asyncio.to_thread(_close_app_sync, app_name, settings)

    @tool
    async def open_website(url_or_name: str) -> str:
        """Open a website URL or common shortcut (youtube, google, gmail, github, wikipedia) in the default browser."""
        key = url_or_name.strip().lower()
        target = WEBSITE_SHORTCUTS.get(key)
        if target is None:
            target = validate_http_url(url_or_name)
        await asyncio.to_thread(webbrowser.open, target)
        if "youtube.com" in target.lower():
            _LAST_YOUTUBE_STATE["active"] = True
        return f"Opened {target} in your browser."

    @tool
    async def search_google(query: str) -> str:
        """Search Google in the default web browser for the given query."""
        url = f"https://www.google.com/search?q={quote_plus(query.strip())}"
        await asyncio.to_thread(webbrowser.open, url)
        return f"Searched Google for '{query}'."

    @tool
    async def search_youtube(query: str, play_first: bool = True) -> str:
        """Search YouTube for a song or video. Reuses the same YouTube tab/page recommendations when YouTube is already open."""
        cleaned = query.strip()
        same_tab_eligible = is_youtube_session_active()

        if play_first and same_tab_eligible:
            clicked = await _try_click_youtube_recommendation(cleaned, settings)
            if clicked is not None:
                return clicked

        target_url: Optional[str] = None
        if play_first:
            target_url = await _find_first_youtube_video_url(cleaned)
        if not target_url:
            target_url = f"https://www.youtube.com/results?search_query={quote_plus(cleaned)}"

        if same_tab_eligible and await asyncio.to_thread(_navigate_same_youtube_tab_sync, target_url):
            _LAST_YOUTUBE_STATE["active"] = True
            _LAST_YOUTUBE_STATE["last_query"] = cleaned
            if play_first and "watch?v=" in target_url:
                return f"Playing '{cleaned}' in the same YouTube tab."
            return f"Searched YouTube for '{cleaned}' in the same tab."

        await asyncio.to_thread(webbrowser.open, target_url)
        _LAST_YOUTUBE_STATE["active"] = True
        _LAST_YOUTUBE_STATE["last_query"] = cleaned
        if play_first and "watch?v=" in target_url:
            return f"Playing top YouTube result for '{cleaned}'."
        return f"Opened YouTube search results for '{cleaned}'."

    return [
        open_application,
        close_application,
        open_website,
        search_google,
        search_youtube,
    ]
