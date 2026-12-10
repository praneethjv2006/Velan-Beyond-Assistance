"""Windowless GUI entrypoint (.pyw) for launching Velan's native desktop HUD via Taskbar/Desktop shortcut."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

if sys.platform == "win32":
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Velan.Assistant.HUD.1")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from velan.ui.desktop_app import launch_desktop_hud  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(launch_desktop_hud())
