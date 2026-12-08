"""File/folder management and local Windows system monitoring tools."""

from __future__ import annotations

import asyncio
from collections import deque
import difflib
import os
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

import psutil
from langchain_core.tools import BaseTool, tool
from send2trash import send2trash

from velan.agent.execution import sync_checkpoint_if_active
from velan.config import VelanSettings
from velan.tools.safety import is_protected_path, resolve_user_path

# Prime psutil CPU percentage counter once at import so subsequent reads are instant (0 ms).
psutil.cpu_percent(interval=None)


def _format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0:
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} PB"


def _get_system_info_sync() -> str:
    now = datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")
    cpu_pct = psutil.cpu_percent(interval=None)
    vm = psutil.virtual_memory()
    ram_used = _format_bytes(vm.used)
    ram_total = _format_bytes(vm.total)

    disk_lines: list[str] = []
    for drive in ("C:\\", "D:\\"):
        if Path(drive).exists():
            du = psutil.disk_usage(drive)
            disk_lines.append(
                f"{drive} {_format_bytes(du.free)} free of {_format_bytes(du.total)} ({du.percent}% used)"
            )

    battery = psutil.sensors_battery()
    bat_str = (
        f"Battery: {battery.percent:.0f}% ({'plugged in' if battery.power_plugged else 'on battery'})"
        if battery is not None
        else "Battery: N/A (desktop or unavailable)"
    )

    return (
        f"Local time: {now}\n"
        f"CPU usage: {cpu_pct:.1f}% ({psutil.cpu_count(logical=False)} physical / {psutil.cpu_count()} logical cores)\n"
        f"RAM usage: {ram_used} / {ram_total} ({vm.percent:.1f}%)\n"
        f"Disks: {'; '.join(disk_lines)}\n"
        f"{bat_str}"
    )


def _list_directory_sync(path: str, max_items: int) -> str:
    target = resolve_user_path(path)
    if not target.exists():
        return f"Directory '{target}' does not exist."
    if not target.is_dir():
        return f"'{target}' is a file, not a directory."

    entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    lines: list[str] = []
    for entry in entries[:max_items]:
        if entry.is_dir():
            lines.append(f"[DIR]  {entry.name}")
        else:
            try:
                size = _format_bytes(entry.stat().st_size)
            except OSError:
                size = "?"
            lines.append(f"[FILE] {entry.name} ({size})")

    extra = f"\n... and {len(entries) - max_items} more." if len(entries) > max_items else ""
    header = f"Contents of {target} ({len(entries)} items):"
    return header + ("\n" + "\n".join(lines) if lines else "\n(empty)") + extra


def _read_text_file_sync(path: str, max_chars: int) -> str:
    target = resolve_user_path(path)
    if not target.exists() or not target.is_file():
        return f"File '{target}' does not exist."
    if target.stat().st_size > 2_000_000:
        return f"File '{target.name}' is larger than 2 MB; refusing to read entire file."
    text = target.read_text(encoding="utf-8", errors="replace")
    if len(text) > max_chars:
        return text[:max_chars] + f"\n... [truncated {len(text) - max_chars} chars]"
    return text or "(empty file)"


def _create_folder_sync(path: str, settings: VelanSettings) -> str:
    target = resolve_user_path(path)
    if is_protected_path(target, settings):
        return f"Blocked: cannot create folder in protected path '{target}'."
    target.mkdir(parents=True, exist_ok=True)
    return f"Folder ready at '{target}'."


def _write_text_file_sync(path: str, content: str, overwrite: bool, settings: VelanSettings) -> str:
    target = resolve_user_path(path)
    if is_protected_path(target, settings):
        return f"Blocked: cannot write inside protected path '{target}'."
    if target.exists() and not overwrite:
        return f"File '{target}' already exists and overwrite=False."
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to '{target}'."


def _move_or_rename_sync(source: str, destination: str, settings: VelanSettings) -> str:
    src = resolve_user_path(source)
    dst = resolve_user_path(destination)
    if is_protected_path(src, settings) or is_protected_path(dst, settings):
        return "Blocked: cannot move protected system paths."
    if not src.exists():
        return f"Source path '{src}' does not exist."
    dst.parent.mkdir(parents=True, exist_ok=True)
    moved = shutil.move(str(src), str(dst))
    return f"Moved '{src.name}' to '{moved}'."


def _delete_to_recycle_bin_sync(path: str, settings: VelanSettings) -> str:
    target = resolve_user_path(path)
    if is_protected_path(target, settings):
        return f"Blocked: cannot delete protected path '{target}'."
    if not target.exists():
        return f"Path '{target}' does not exist."
    send2trash(str(target))
    return f"Moved '{target}' to the Recycle Bin."


_SKIP_SEARCH_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "myenv",
        "env",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
        "target",
        "$recycle.bin",
        "system volume information",
        "windows",
        "programdata",
        "appdata",
        "program files",
        "program files (x86)",
        "recovery",
        "perflogs",
    }
)
_PROJECT_MARKERS = (".git", "pyproject.toml", "package.json", "requirements.txt", "readme.md")


def _clean_path_query(query: str) -> str:
    q = query.strip().strip('"').strip("'").rstrip(".!?").strip()
    q = re.sub(r"^(?:the|my|a|an)\s+", "", q, flags=re.IGNORECASE)
    q = re.sub(r"\s+(?:folder|directory|project|repo|repository|file)$", "", q, flags=re.IGNORECASE)
    return q.strip()


def _get_search_roots(settings: VelanSettings) -> list[Path]:
    """Build ordered, safe search roots (workspace parent, user dirs, and local fixed drives)."""
    home = Path.home()
    candidates: list[Path] = [
        settings.project_root.parent,
        home / "Desktop",
        home / "Documents",
        home / "Downloads",
        home / "OneDrive" / "Desktop",
        home / "OneDrive" / "Documents",
        home,
    ]
    try:
        for part in psutil.disk_partitions(all=False):
            mp = Path(part.mountpoint)
            if "cdrom" in (part.opts or "").lower():
                continue
            candidates.append(mp)
    except Exception:
        for drv in ("D:\\", "E:\\", "F:\\", "C:\\"):
            candidates.append(Path(drv))

    roots: list[Path] = []
    seen: set[str] = set()
    for p in candidates:
        try:
            res = p.resolve()
            key = str(res).lower()
            if key not in seen and res.exists() and res.is_dir():
                seen.add(key)
                roots.append(res)
        except OSError:
            continue
    return roots


def _score_path_match(entry: Path, q_lower: str, q_compact: str, depth: int, kind: str) -> float:
    name_l = entry.name.lower()
    stem_l = entry.stem.lower()
    name_c = re.sub(r"[^a-z0-9]", "", name_l)

    if name_l == q_lower or stem_l == q_lower or (q_compact and name_c == q_compact):
        base = 100.0
    elif name_l.startswith(q_lower) or (q_compact and len(q_compact) >= 3 and name_c.startswith(q_compact)):
        base = 92.0
    elif q_lower in name_l or (q_compact and len(q_compact) >= 3 and q_compact in name_c):
        base = 84.0
    else:
        ratio = max(
            difflib.SequenceMatcher(None, q_lower, name_l).ratio(),
            difflib.SequenceMatcher(None, q_compact, name_c).ratio() if (q_compact and name_c) else 0.0,
        )
        if ratio < 0.64:
            return 0.0
        base = ratio * 75.0

    if kind == "folder" and entry.is_dir():
        base += 6.0
    elif kind == "file" and entry.is_file():
        base += 6.0

    # Bonus for shallower matches and recognizable code/project folders
    base += max(0.0, 5.0 - depth * 1.2)
    if entry.is_dir():
        try:
            if any((entry / m).exists() for m in _PROJECT_MARKERS):
                base += 4.0
        except OSError:
            pass
    return base


def find_matching_paths_sync(
    query: str,
    settings: VelanSettings,
    kind: Literal["any", "folder", "file"] = "any",
    max_results: int = 6,
    time_budget_s: float = 1.6,
    search_roots: list[Path] | None = None,
) -> list[Path]:
    """Search user directories and local drives (bounded BFS) for matching folders/projects/files."""
    cleaned = _clean_path_query(query)
    if not cleaned:
        return []

    # Direct existing path or shortcut (e.g., 'desktop', 'D:\\Projects')
    try:
        direct = resolve_user_path(query)
        if direct.exists() and not is_protected_path(direct, settings):
            if kind == "any" or (kind == "folder" and direct.is_dir()) or (kind == "file" and direct.is_file()):
                return [direct]
    except Exception:
        pass

    q_lower = cleaned.lower()
    q_compact = re.sub(r"[^a-z0-9]", "", q_lower)
    roots = search_roots if search_roots is not None else _get_search_roots(settings)

    deadline = time.monotonic() + time_budget_s
    visited_dirs: set[str] = set()
    matched: dict[str, tuple[float, Path]] = {}
    queue: deque[tuple[Path, int]] = deque((r, 0) for r in roots)

    while queue and time.monotonic() < deadline:
        sync_checkpoint_if_active()
        cur_dir, depth = queue.popleft()
        cur_key = str(cur_dir).lower()
        if cur_key in visited_dirs:
            continue
        visited_dirs.add(cur_key)

        max_depth = 3 if cur_dir == Path("C:\\") else 4
        if depth >= max_depth:
            continue

        try:
            with os.scandir(cur_dir) as it:
                entries = list(it)
        except OSError:
            continue

        for de in entries:
            if time.monotonic() >= deadline:
                break
            d_name_l = de.name.lower()
            if d_name_l.startswith("$") or d_name_l in _SKIP_SEARCH_DIRS:
                continue

            p = Path(de.path)
            if is_protected_path(p, settings):
                continue

            try:
                is_dir = de.is_dir(follow_symlinks=False)
                is_file = de.is_file(follow_symlinks=False)
            except OSError:
                continue

            if (kind == "any") or (kind == "folder" and is_dir) or (kind == "file" and is_file):
                score = _score_path_match(p, q_lower, q_compact, depth + 1, kind)
                if score > 0.0:
                    p_key = str(p.resolve()).lower()
                    prev = matched.get(p_key)
                    if prev is None or score > prev[0]:
                        matched[p_key] = (score, p.resolve())

            if is_dir and depth + 1 < max_depth:
                queue.append((p, depth + 1))

        # Stop early once we already have a strong exact folder/file hit at shallow depth
        if matched and any(sc >= 104.0 for sc, _ in matched.values()) and depth >= 1:
            break

    ranked = sorted(matched.values(), key=lambda pair: (-pair[0], len(str(pair[1]))))
    return [p for _, p in ranked[:max_results]]


def _resolve_vscode_executable() -> str | None:
    """Locate VS Code executable (preferring Code.exe to avoid console flashes, then code.cmd)."""
    candidates = [
        Path(os.environ.get("LocalAppData", "")) / "Programs" / "Microsoft VS Code" / "Code.exe",
        Path(r"C:\Program Files\Microsoft VS Code\Code.exe"),
        Path(r"C:\Program Files (x86)\Microsoft VS Code\Code.exe"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    for name in ("code.cmd", "code", "Code.exe"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _open_local_path_sync(
    query_or_path: str,
    settings: VelanSettings,
    app: Literal["default", "vscode", "explorer", "notepad"] = "default",
    kind: Literal["any", "folder", "file"] = "any",
    new_window: bool = True,
) -> str:
    """Find a local folder/project/file by name or path and open it in VS Code, Explorer, or default app."""
    sync_checkpoint_if_active()
    matches = find_matching_paths_sync(query_or_path, settings, kind=kind, max_results=5)
    if not matches:
        return f"Could not find any folder or file matching '{query_or_path}' on your computer."

    target = matches[0]
    if is_protected_path(target, settings):
        return f"Blocked: cannot open protected system path '{target}'."

    if app == "vscode":
        exe = _resolve_vscode_executable()
        if not exe:
            return f"Found '{target}', but VS Code executable could not be located."
        flag = "-n" if new_window else "-r"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if exe.lower().endswith(".cmd") else 0
        subprocess.Popen([exe, flag, str(target)], shell=False, creationflags=creationflags)
        mode_desc = "a new VS Code window" if new_window else "VS Code"
        return f"Found '{target}' and opened it in {mode_desc}."

    if app == "explorer":
        if target.is_file():
            subprocess.Popen(["explorer.exe", "/select,", str(target)], shell=False)
        else:
            subprocess.Popen(["explorer.exe", str(target)], shell=False)
        return f"Found '{target}' and opened it in File Explorer."

    if app == "notepad":
        if target.is_dir():
            return f"'{target}' is a folder, not a text file."
        subprocess.Popen(["notepad.exe", str(target)], shell=False)
        return f"Opened '{target}' in Notepad."

    os.startfile(str(target))  # type: ignore[attr-defined]
    return f"Found and opened '{target}'."


def build_files_system_tools(settings: VelanSettings) -> list[BaseTool]:
    """Create file, folder, and system information tools."""

    @tool
    async def get_system_info() -> str:
        """Get current local date/time, CPU usage, RAM usage, disk space, and battery status."""
        return await asyncio.to_thread(_get_system_info_sync)

    @tool
    async def find_path(
        query: str,
        kind: Literal["any", "folder", "file"] = "any",
    ) -> str:
        """Search local folders, projects, and files across user directories and drives by name.

        Args:
            query: Folder, project, or file name to locate (e.g. 'Projects', 'Velan', 'resume.pdf').
            kind: 'any' (default), 'folder', or 'file'.
        """
        matches = await asyncio.to_thread(find_matching_paths_sync, query, settings, kind)
        if not matches:
            return f"No folders or files found matching '{query}'."
        return "Found matching path(s):\n" + "\n".join(f"- {p}" for p in matches)

    @tool
    async def open_local_path(
        query_or_path: str,
        app: Literal["default", "vscode", "explorer", "notepad"] = "default",
        kind: Literal["any", "folder", "file"] = "any",
        new_window: bool = True,
    ) -> str:
        """Find a local folder, project, or file by name/path and open it (e.g. in a new VS Code window or File Explorer).

        Args:
            query_or_path: Folder/project/file name (e.g. 'Projects', 'Velan') or full path.
            app: 'vscode' (opens in VS Code), 'explorer', 'notepad', or 'default'.
            kind: 'any' (default), 'folder', or 'file'.
            new_window: When app='vscode', True opens a new VS Code window (-n), False reuses current (-r).
        """
        return await asyncio.to_thread(_open_local_path_sync, query_or_path, settings, app, kind, new_window)

    @tool
    async def list_directory(path: str = "desktop", max_items: int = 40) -> str:
        """List files and folders in a path or shortcut ('desktop', 'documents', 'downloads', or full path)."""
        return await asyncio.to_thread(_list_directory_sync, path, max_items)

    @tool
    async def read_text_file(path: str, max_chars: int = 2000) -> str:
        """Read the contents of a UTF-8 text file."""
        return await asyncio.to_thread(_read_text_file_sync, path, max_chars)

    @tool
    async def create_folder(path: str) -> str:
        """Create a new folder at the specified path or user shortcut."""
        return await asyncio.to_thread(_create_folder_sync, path, settings)

    @tool
    async def write_text_file(path: str, content: str, overwrite: bool = False) -> str:
        """Write text to a file. Setting overwrite=True on an existing file requires confirmation."""
        return await asyncio.to_thread(_write_text_file_sync, path, content, overwrite, settings)

    @tool
    async def move_or_rename_path(source: str, destination: str) -> str:
        """Move or rename a file or folder."""
        return await asyncio.to_thread(_move_or_rename_sync, source, destination, settings)

    @tool
    async def delete_to_recycle_bin(path: str) -> str:
        """Move a file or folder to the Windows Recycle Bin. Always requires user confirmation."""
        return await asyncio.to_thread(_delete_to_recycle_bin_sync, path, settings)

    return [
        get_system_info,
        find_path,
        open_local_path,
        list_directory,
        read_text_file,
        create_folder,
        write_text_file,
        move_or_rename_path,
        delete_to_recycle_bin,
    ]
