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
from typing import TYPE_CHECKING, Literal, Optional

import psutil
from langchain_core.tools import BaseTool, tool
from send2trash import send2trash

from velan.agent.execution import sync_checkpoint_if_active
from velan.config import VelanSettings
from velan.tools.safety import is_protected_path, resolve_user_path

if TYPE_CHECKING:
    from velan.memory.sqlite_store import SQLiteMemoryStore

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


def _active_editor_filename_hint() -> tuple[str, str]:
    """Return (filename_hint, workspace_hint) from the current foreground editor window title."""
    title = ""
    try:
        import win32gui

        hwnd = win32gui.GetForegroundWindow()
        if hwnd:
            title = (win32gui.GetWindowText(hwnd) or "").strip()
    except Exception:
        title = ""

    if not title:
        try:
            import pygetwindow as gw

            win = gw.getActiveWindow()
            title = (win.title or "").strip() if win else ""
        except Exception:
            title = ""

    if not title:
        return "", ""

    lower = title.lower()
    if "visual studio code" in lower or lower.endswith(" - code"):
        parts = [p.strip() for p in title.split(" - ") if p.strip()]
        fname = parts[0].lstrip("●•* ").strip() if parts else ""
        ws = parts[1] if len(parts) >= 3 else ""
        return fname, ws
    if " - notepad" in lower:
        fname = title.rsplit(" - ", 1)[0].lstrip("*● ").strip()
        return fname, ""
    return "", ""


def _summarize_large_file_text(text: str, max_chars: int, is_markdown: bool = False) -> str:
    """Keep top intro/imports, middle structural headings (def/class or markdown #), and tail within max_chars."""
    if len(text) <= max_chars:
        return text

    head_budget = int(max_chars * 0.50)
    outline_budget = int(max_chars * 0.28)
    tail_budget = max(0, max_chars - head_budget - outline_budget)

    head = text[:head_budget].rstrip()
    tail = text[-tail_budget:].lstrip() if tail_budget > 0 else ""

    middle = text[head_budget : max(head_budget, len(text) - tail_budget)]
    outline_lines: list[str] = []
    used = 0
    for ln in middle.splitlines():
        s = ln.strip()
        is_def = s.startswith(("def ", "async def ", "class ", "export ", "function "))
        is_md_heading = is_markdown and s.startswith(("# ", "## ", "### "))
        if is_def or is_md_heading:
            if used + len(s) + 1 > outline_budget:
                break
            outline_lines.append(s[:90])
            used += len(s) + 1

    parts = [head]
    if outline_lines:
        parts.append("... [key definitions/headings in middle] ...\n" + "\n".join(outline_lines))
    else:
        parts.append(f"... [omitted {len(text) - head_budget - tail_budget} chars] ...")
    if tail:
        parts.append("... [end of file] ...\n" + tail)
    return "\n".join(parts)


def _launch_file_in_app(target: Path, app: str) -> str:
    """Open an already-resolved file path in VS Code (-r), Notepad, or OS default."""
    if app == "vscode":
        exe = _resolve_vscode_executable()
        if exe:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if exe.lower().endswith(".cmd") else 0
            subprocess.Popen([exe, "-r", str(target)], shell=False, creationflags=creationflags)
            return " (opened in VS Code)"
        return ""
    if app == "notepad":
        subprocess.Popen(["notepad.exe", str(target)], shell=False)
        return " (opened in Notepad)"
    if app == "default":
        os.startfile(str(target))  # type: ignore[attr-defined]
        return " (opened)"
    return ""


def _read_text_file_sync(
    path: str,
    max_chars: int = 3200,
    settings: VelanSettings | None = None,
    open_in_app: Literal["none", "vscode", "default", "notepad"] = "none",
) -> str:
    sync_checkpoint_if_active()
    raw = (path or "").strip()
    is_current_alias = raw.lower() in {
        "",
        "current",
        "this file",
        "current file",
        "opened file",
        "active file",
        "currently opened file",
    }

    target: Path | None = None
    direct_match = False

    if is_current_alias:
        fname, ws = _active_editor_filename_hint()
        if not fname:
            return "Could not detect the currently opened file from the active window. Please say the filename."
        raw = fname
        if ws and settings is not None:
            ws_matches = find_matching_paths_sync(ws, settings, kind="folder", max_results=2, time_budget_s=0.6)
            if ws_matches:
                in_ws = find_matching_paths_sync(
                    fname,
                    settings,
                    kind="file",
                    max_results=3,
                    time_budget_s=0.8,
                    search_roots=[ws_matches[0]],
                )
                if in_ws:
                    target = in_ws[0]

    if target is None:
        candidate = resolve_user_path(raw)
        if candidate.exists() and candidate.is_file():
            target = candidate
            direct_match = True
        elif settings is not None:
            rel = (settings.project_root / raw).resolve()
            if rel.exists() and rel.is_file():
                target = rel
                direct_match = True
            else:
                found = find_matching_paths_sync(raw, settings, kind="file", max_results=3, time_budget_s=1.2)
                if found:
                    target = found[0]

    if target is None or not target.exists() or not target.is_file():
        return f"File '{raw or path}' was not found on your computer."

    if settings is not None and is_protected_path(target, settings):
        return f"Blocked: cannot read protected system path '{target}'."

    if target.stat().st_size > 2_000_000:
        return f"File '{target.name}' is larger than 2 MB; refusing to read entire file."

    opened_note = ""
    if open_in_app != "none":
        try:
            opened_note = _launch_file_in_app(target, open_in_app)
        except Exception:
            opened_note = ""

    text = target.read_text(encoding="utf-8", errors="replace")
    if not text:
        return f"File: {target}{opened_note}\n(empty file)" if not direct_match else "(empty file)"

    if direct_match and open_in_app == "none" and len(text) <= max_chars:
        return text

    line_count = len(text.splitlines())
    body = _summarize_large_file_text(
        text,
        max_chars=max_chars,
        is_markdown=target.suffix.lower() in {".md", ".markdown", ".txt", ".rst"},
    )
    return f"File: {target} ({line_count} lines){opened_note}\nContent:\n{body}"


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
    _PATH_MATCH_CACHE.clear()
    return f"Moved '{src.name}' to '{moved}'."


def _delete_to_recycle_bin_sync(path: str, settings: VelanSettings) -> str:
    target = resolve_user_path(path)
    if is_protected_path(target, settings):
        return f"Blocked: cannot delete protected path '{target}'."
    if not target.exists():
        return f"Path '{target}' does not exist."
    send2trash(str(target))
    _PATH_MATCH_CACHE.clear()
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
_PATH_MATCH_CACHE: dict[tuple[tuple[str, ...], str, str], tuple[float, list[Path]]] = {}
_PATH_CACHE_TTL_S = 20.0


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

    cache_key = (tuple(str(r).lower() for r in roots), q_lower, kind)
    cached_entry = _PATH_MATCH_CACHE.get(cache_key)
    if cached_entry is not None:
        ts, cached_paths = cached_entry
        if (time.monotonic() - ts) <= _PATH_CACHE_TTL_S and all(p.exists() for p in cached_paths):
            return list(cached_paths[:max_results])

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
    out = [p for _, p in ranked[:max_results]]
    if out:
        _PATH_MATCH_CACHE[cache_key] = (time.monotonic(), list(out))
    return out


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


def _is_explicit_path_string(query: str) -> bool:
    return any(sep in query for sep in ("\\", "/", ":"))


def _extract_quoted_existing_path(result: str) -> Optional[Path]:
    match = re.search(r"'([^']+)'", result)
    if not match:
        return None
    candidate = Path(match.group(1))
    return candidate if candidate.exists() else None


def _extract_read_header_path(result: str) -> Optional[Path]:
    match = re.match(
        r"^File:\s+(.+?)(?:\s+\(\d+\s+lines\))?(?:\s+\(opened.*?\))?\r?\n",
        result,
    )
    if not match:
        return None
    candidate = Path(match.group(1).strip())
    return candidate if candidate.exists() and candidate.is_file() else None


def build_files_system_tools(
    settings: VelanSettings,
    sqlite_store: Optional["SQLiteMemoryStore"] = None,
) -> list[BaseTool]:
    """Create file, folder, and system information tools."""

    async def _remember_path(query: str, target: Path) -> None:
        if sqlite_store is None or _is_explicit_path_string(query):
            return
        cleaned = _clean_path_query(query)
        if not cleaned:
            return
        resolved_kind = "folder" if target.is_dir() else "file"
        await sqlite_store.upsert_cached_path(cleaned, target, kind=resolved_kind)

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
        cleaned = _clean_path_query(query)
        if sqlite_store is not None and cleaned and not _is_explicit_path_string(query):
            cached = await sqlite_store.get_cached_path(cleaned, kind=kind)
            if cached is not None:
                return f"Found matching path(s):\n- {cached}"

        matches = await asyncio.to_thread(find_matching_paths_sync, query, settings, kind)
        if not matches:
            return f"No folders or files found matching '{query}'."
        await _remember_path(query, matches[0])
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
        lookup = query_or_path
        cleaned = _clean_path_query(query_or_path)
        used_cache = False
        if sqlite_store is not None and cleaned and not _is_explicit_path_string(query_or_path):
            cached = await sqlite_store.get_cached_path(cleaned, kind=kind)
            if cached is not None:
                lookup = str(cached)
                used_cache = True

        result = await asyncio.to_thread(_open_local_path_sync, lookup, settings, app, kind, new_window)
        if not used_cache and sqlite_store is not None:
            resolved = _extract_quoted_existing_path(result)
            if resolved is not None:
                await _remember_path(query_or_path, resolved)
        return result

    @tool
    async def list_directory(path: str = "desktop", max_items: int = 40) -> str:
        """List files and folders in a path or shortcut ('desktop', 'documents', 'downloads', or full path)."""
        return await asyncio.to_thread(_list_directory_sync, path, max_items)

    @tool
    async def read_text_file(
        path: str = "current",
        max_chars: int = 3200,
        open_in_app: Literal["none", "vscode", "default", "notepad"] = "none",
    ) -> str:
        """Find, optionally open, and read a text/code/markdown file to answer questions or summarize it.

        Args:
            path: Filename, full path, user shortcut, or 'current' for the currently opened editor file.
            max_chars: Maximum characters to return (large files keep intro, key definitions, and ending).
            open_in_app: Set to 'vscode', 'notepad', or 'default' if asked to also open the file while reading it.
        """
        raw = (path or "").strip()
        is_alias = raw.lower() in {
            "",
            "current",
            "this file",
            "current file",
            "opened file",
            "active file",
            "currently opened file",
        }
        lookup = path
        used_cache = False
        if (
            sqlite_store is not None
            and not is_alias
            and not _is_explicit_path_string(raw)
            and not resolve_user_path(raw).exists()
            and not (settings.project_root / raw).exists()
        ):
            cleaned = _clean_path_query(raw)
            if cleaned:
                cached = await sqlite_store.get_cached_path(cleaned, kind="file")
                if cached is not None:
                    lookup = str(cached)
                    used_cache = True

        result = await asyncio.to_thread(_read_text_file_sync, lookup, max_chars, settings, open_in_app)
        if not used_cache and sqlite_store is not None and not is_alias:
            resolved = _extract_read_header_path(result)
            if resolved is not None:
                await _remember_path(raw, resolved)
        return result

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
        result = await asyncio.to_thread(_move_or_rename_sync, source, destination, settings)
        if sqlite_store is not None and result.startswith("Moved "):
            await sqlite_store.invalidate_cached_paths(path=resolve_user_path(source))
            await sqlite_store.invalidate_cached_paths(path=resolve_user_path(destination))
        return result

    @tool
    async def delete_to_recycle_bin(path: str) -> str:
        """Move a file or folder to the Windows Recycle Bin. Always requires user confirmation."""
        result = await asyncio.to_thread(_delete_to_recycle_bin_sync, path, settings)
        if sqlite_store is not None and result.startswith("Moved "):
            await sqlite_store.invalidate_cached_paths(path=resolve_user_path(path))
        return result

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
