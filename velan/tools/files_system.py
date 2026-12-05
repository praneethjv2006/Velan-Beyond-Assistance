"""File/folder management and local Windows system monitoring tools."""

from __future__ import annotations

import asyncio
import shutil
from datetime import datetime
from pathlib import Path

import psutil
from langchain_core.tools import BaseTool, tool
from send2trash import send2trash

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


def build_files_system_tools(settings: VelanSettings) -> list[BaseTool]:
    """Create file, folder, and system information tools."""

    @tool
    async def get_system_info() -> str:
        """Get current local date/time, CPU usage, RAM usage, disk space, and battery status."""
        return await asyncio.to_thread(_get_system_info_sync)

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
        list_directory,
        read_text_file,
        create_folder,
        write_text_file,
        move_or_rename_path,
        delete_to_recycle_bin,
    ]
