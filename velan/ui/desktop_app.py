"""Standalone native Windows desktop app launcher for Velan (pywebview + system tray + taskbar icon)."""

from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import httpx
from PIL import Image, ImageDraw

from velan.config import VelanSettings, get_settings
from velan.ui.events import UIEventBus
from velan.ui.server import HUDServer

logger = logging.getLogger(__name__)

APP_USER_MODEL_ID = "Velan.Assistant.HUD.1"
WINDOW_TITLE = "Velan AI Assistant"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_ICON_PATH = ASSETS_DIR / "velan.ico"
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def set_windows_app_id(app_id: str = APP_USER_MODEL_ID) -> None:
    """Bind a dedicated Windows AppUserModelID so the taskbar shows Velan's own icon."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass


def render_velan_icon_image(size: int = 256) -> Image.Image:
    """Draw a futuristic glowing J.A.R.V.I.S.-style arc reactor icon using Pillow."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = cy = size // 2
    pad = max(4, size // 24)

    # Dark circular metallic plate
    draw.ellipse(
        (pad, pad, size - pad, size - pad),
        fill=(4, 12, 28, 255),
        outline=(0, 229, 255, 220),
        width=max(2, size // 32),
    )

    # Outer segmented cyan arcs
    r2 = int(size * 0.38)
    w_arc = max(2, size // 22)
    draw.arc((cx - r2, cy - r2, cx + r2, cy + r2), start=25, end=155, fill=(0, 229, 255, 255), width=w_arc)
    draw.arc((cx - r2, cy - r2, cx + r2, cy + r2), start=205, end=335, fill=(0, 229, 255, 255), width=w_arc)

    # Mid cyan/ice telemetry ring
    r3 = int(size * 0.27)
    draw.ellipse((cx - r3, cy - r3, cx + r3, cy + r3), outline=(124, 238, 255, 190), width=max(1, size // 48))

    # Glowing inner reactor core
    r4 = int(size * 0.16)
    draw.ellipse(
        (cx - r4, cy - r4, cx + r4, cy + r4),
        fill=(0, 229, 255, 235),
        outline=(230, 250, 255, 255),
        width=max(1, size // 48),
    )
    r5 = int(size * 0.07)
    draw.ellipse((cx - r5, cy - r5, cx + r5, cy + r5), fill=(235, 252, 255, 255))
    return img


def ensure_velan_icon(icon_path: Path = DEFAULT_ICON_PATH) -> tuple[Path, Image.Image]:
    """Return (path, image) using the existing .ico on disk, generating one only if missing."""
    icon_path.parent.mkdir(parents=True, exist_ok=True)
    if icon_path.exists():
        try:
            with Image.open(icon_path) as loaded:
                img = loaded.convert("RGBA")
            return icon_path, img
        except Exception as exc:
            logger.warning("Failed reading custom icon %s (%s); generating fallback.", icon_path, exc)
    img = render_velan_icon_image(256)
    img.save(
        icon_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    return icon_path, img


def refresh_windows_icon_cache() -> None:
    """Notify Windows Shell/Explorer that shortcut or file icons changed."""
    if sys.platform != "win32":
        return
    try:
        # SHCNE_ASSOCCHANGED (0x08000000), SHCNF_IDLIST (0x0000)
        ctypes.windll.shell32.SHChangeNotify(0x08000000, 0x0000, None, None)
    except Exception:
        pass


def _resolve_pythonw() -> Path:
    exe = Path(sys.executable)
    pw = exe.with_name("pythonw.exe")
    return pw if pw.exists() else exe


def stamp_window_app_user_model_id(
    hwnd: int,
    *,
    app_id: str = APP_USER_MODEL_ID,
    icon_path: Path = DEFAULT_ICON_PATH,
    relaunch_command: Optional[str] = None,
) -> bool:
    """Apply explicit AppUserModel properties onto a live Win32 HWND so Windows Taskbar groups under one icon."""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        import pythoncom
        from win32com.propsys import propsys, pscon

        if relaunch_command is None:
            pw = _resolve_pythonw()
            launcher = PROJECT_ROOT / "launch_velan_hud.pyw"
            relaunch_command = f'"{pw}" "{launcher}"'

        store = propsys.SHGetPropertyStoreForWindow(int(hwnd), propsys.IID_IPropertyStore)
        store.SetValue(pscon.PKEY_AppUserModel_ID, propsys.PROPVARIANTType(app_id, pythoncom.VT_LPWSTR))
        store.SetValue(
            pscon.PKEY_AppUserModel_RelaunchCommand,
            propsys.PROPVARIANTType(relaunch_command, pythoncom.VT_LPWSTR),
        )
        store.SetValue(
            pscon.PKEY_AppUserModel_RelaunchDisplayNameResource,
            propsys.PROPVARIANTType("Velan AI", pythoncom.VT_LPWSTR),
        )
        store.SetValue(
            pscon.PKEY_AppUserModel_RelaunchIconResource,
            propsys.PROPVARIANTType(f"{icon_path},0", pythoncom.VT_LPWSTR),
        )
        store.Commit()
        return True
    except Exception as exc:
        logger.debug("Failed to stamp window AppUserModelID: %s", exc)
        return False


def create_windows_shortcut(
    lnk_path: Path,
    *,
    target_exe: Path,
    arguments: str,
    working_dir: Path,
    icon_path: Path,
    description: str = "Launch Velan J.A.R.V.I.S. AI Assistant",
    app_id: str = APP_USER_MODEL_ID,
) -> Path:
    """Create a Windows .lnk shortcut with System.AppUserModel.ID stamped so taskbar pinning never duplicates."""
    import pythoncom
    from win32com.propsys import propsys, pscon
    from win32com.shell import shell

    lnk_path.parent.mkdir(parents=True, exist_ok=True)
    link = pythoncom.CoCreateInstance(
        shell.CLSID_ShellLink,
        None,
        pythoncom.CLSCTX_INPROC_SERVER,
        shell.IID_IShellLink,
    )
    link.SetPath(str(target_exe))
    link.SetArguments(arguments)
    link.SetWorkingDirectory(str(working_dir))
    link.SetIconLocation(str(icon_path), 0)
    link.SetDescription(description)

    prop_store = link.QueryInterface(propsys.IID_IPropertyStore)
    prop_store.SetValue(
        pscon.PKEY_AppUserModel_ID,
        propsys.PROPVARIANTType(app_id, pythoncom.VT_LPWSTR),
    )
    prop_store.Commit()

    persist = link.QueryInterface(pythoncom.IID_IPersistFile)
    persist.Save(str(lnk_path), 0)
    return lnk_path


def install_shortcuts(
    *,
    no_wake_word: bool = False,
    no_speaker_verify: bool = False,
) -> list[Path]:
    """Create/update Desktop, Start Menu, and any already-pinned Taskbar .lnk shortcuts with matching AppUserModelID."""
    icon_path, _ = ensure_velan_icon()
    pythonw = _resolve_pythonw()
    if no_wake_word or no_speaker_verify:
        parts = ["-m", "velan.main", "--ui"]
        if no_wake_word:
            parts.append("--no-wake-word")
        if no_speaker_verify:
            parts.append("--no-speaker-verify")
        args_str = " ".join(parts)
    else:
        args_str = f'"{PROJECT_ROOT / "launch_velan_hud.pyw"}"'

    targets: list[Path] = []
    if sys.platform == "win32":
        from win32com.shell import shell, shellcon

        desktop = Path(shell.SHGetFolderPath(0, shellcon.CSIDL_DESKTOPDIRECTORY, None, 0))
        programs = Path(shell.SHGetFolderPath(0, shellcon.CSIDL_PROGRAMS, None, 0))
        targets.append(desktop / "Velan AI.lnk")
        targets.append(programs / "Velan AI.lnk")

        pinned = (
            Path(os.environ.get("APPDATA", ""))
            / "Microsoft"
            / "Internet Explorer"
            / "Quick Launch"
            / "User Pinned"
            / "TaskBar"
            / "Velan AI.lnk"
        )
        if pinned.exists():
            targets.append(pinned)

    created: list[Path] = []
    for lnk in targets:
        create_windows_shortcut(
            lnk,
            target_exe=pythonw,
            arguments=args_str,
            working_dir=PROJECT_ROOT,
            icon_path=icon_path,
        )
        created.append(lnk)
    refresh_windows_icon_cache()
    return created


def pick_available_port(host: str = "127.0.0.1", preferred_port: int = 8765) -> int:
    """Return preferred_port if free, otherwise ask the OS for an open loopback port."""
    for port in (preferred_port, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    return preferred_port


def activate_existing_hud(host: str = "127.0.0.1", port: int = 8765) -> bool:
    """If an existing Velan HUD instance is already running, focus it instead of opening a second icon."""
    is_open = False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.08)
        is_open = probe.connect_ex((host, int(port))) == 0

    if is_open:
        base = f"http://{host}:{port}"
        try:
            with httpx.Client(timeout=0.35) as client:
                health = client.get(f"{base}/api/health")
                if health.status_code == 200 and health.json().get("app") == "velan-hud":
                    client.post(f"{base}/api/activate")
                    return True
        except Exception:
            pass

    if sys.platform == "win32":
        try:
            import win32con
            import win32gui

            hwnd = win32gui.FindWindow(None, WINDOW_TITLE)
            if hwnd:
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
                win32gui.SetForegroundWindow(hwnd)
                return True
        except Exception:
            pass
    return False


async def _run_ui_backend(
    settings: VelanSettings,
    bus: UIEventBus,
    server: HUDServer,
    *,
    thread_id: str,
    no_tts: bool,
    stop_signal: threading.Event,
) -> None:
    # Start FastAPI/uvicorn FIRST (<100ms) before importing heavy ML/browser modules so the HUD never shows 404/Not Found
    bus.bind_loop(asyncio.get_running_loop())
    bus.update_state(status="starting", detail="Opening HUD — initializing Velan subsystems...")
    await server.start()

    from velan.main import _setup_logging, check_ollama_ready, run_voice_loop
    from velan.memory.semantic_store import SemanticMemoryStore
    from velan.memory.sqlite_store import SQLiteMemoryStore

    _setup_logging(settings)

    external_exit = asyncio.Event()

    async def _watch_stop_signal() -> None:
        while not stop_signal.is_set() and not external_exit.is_set():
            await asyncio.sleep(0.15)
        external_exit.set()

    stop_watcher = asyncio.create_task(_watch_stop_signal())

    sqlite_store = SQLiteMemoryStore(settings.memory_db_path)
    semantic_store = SemanticMemoryStore(settings.chroma_dir, enabled=settings.enable_semantic_memory)

    # Seed previous chat/voice history into the HUD immediately (~30ms) before model init
    try:
        await sqlite_store.initialize()
        server.set_sqlite_store(sqlite_store)
        past_turns = await sqlite_store.get_recent_turns(thread_id, limit=50)
        bus.seed_history(past_turns)
    except Exception as exc:
        logger.debug("Early HUD history seed skipped: %s", exc)

    agent: Any = None
    stt: Any = None
    tts: Any = None
    verifier: Any = None
    warmup_task: Optional[asyncio.Task[Any]] = None

    try:
        bus.update_state(status="starting", detail="Loading voice & AI modules in parallel...")

        def _build_agent_sync() -> Any:
            from velan.agent.graph import VelanAgent

            return VelanAgent(settings, sqlite_store, semantic_store)

        def _build_stt_sync() -> Any:
            from velan.stt.whisper_stt import WhisperSTT

            return WhisperSTT(settings)

        async def _load_tts() -> Any:
            if no_tts:
                return None
            from velan.tts.piper_tts import PiperTTS

            return await asyncio.to_thread(PiperTTS, settings)

        async def _load_verifier() -> Any:
            if not settings.speaker_verify_enabled or not settings.speaker_model_path.exists():
                return None
            from velan.voice.speaker_verifier import SpeakerVerifier

            def _init_sync() -> Any:
                v = SpeakerVerifier(settings)
                v.ensure_enrolled()
                return v

            return await asyncio.to_thread(_init_sync)

        async def _start_stt() -> Any:
            instance = await asyncio.to_thread(_build_stt_sync)
            await instance.start()
            return instance

        ollama_res, agent_res, tts_res, verifier_res, stt_res = await asyncio.gather(
            check_ollama_ready(settings),
            asyncio.to_thread(_build_agent_sync),
            _load_tts(),
            _load_verifier(),
            _start_stt(),
        )
        ok_ollama, msg_ollama = ollama_res
        agent = agent_res
        tts = tts_res
        verifier = verifier_res
        stt = stt_res

        if not ok_ollama:
            bus.update_state(status="stopped", detail="Ollama not ready")
            bus.publish("system_notice", text=msg_ollama)
            await external_exit.wait()
            return

        if stop_signal.is_set():
            return

        await agent.initialize()
        # Pre-warm Ollama KV-cache in background so the HUD & fast-path become usable immediately
        warmup_task = asyncio.create_task(agent.warmup())

        from velan.audio.listener import VoiceListener

        listener = VoiceListener(settings)
        await run_voice_loop(
            settings,
            agent,
            stt,
            tts,
            listener,
            thread_id,
            verifier=verifier,
            ui_bus=bus,
            external_exit=external_exit,
        )
    except Exception as exc:
        logger.exception("Desktop HUD backend error: %s", exc)
        bus.update_state(status="stopped", detail=f"Backend error: {exc}")
        bus.publish("system_notice", text=f"Velan backend error: {exc}")
        await external_exit.wait()
    finally:
        for bg in (warmup_task, stop_watcher):
            if bg is not None and not bg.done():
                bg.cancel()
                try:
                    await bg
                except BaseException:
                    pass
        if tts is not None:
            tts.stop_speaking()
        if stt is not None:
            await stt.stop()
        if agent is not None:
            await agent.close()
        else:
            await sqlite_store.close()
        await server.stop()


def launch_desktop_hud(
    *,
    settings: Optional[VelanSettings] = None,
    no_wake_word: bool = False,
    no_speaker_verify: bool = False,
    no_tts: bool = False,
    thread_id: Optional[str] = None,
) -> int:
    """Launch Velan as a standalone native desktop app (pywebview Edge WebView2 + tray icon)."""
    # Set explicit Windows AppUserModelID BEFORE importing pystray / pywebview / pythonnet
    set_windows_app_id()

    cfg = settings or get_settings()
    if no_wake_word:
        cfg.wake_word_enabled = False
    if no_speaker_verify:
        cfg.speaker_verify_enabled = False

    # Single-instance check: focus existing window instead of spawning a second taskbar button
    if activate_existing_hud(cfg.ui_host, cfg.ui_port):
        return 0

    import pystray
    import webview

    icon_path, icon_img = ensure_velan_icon()
    port = pick_available_port(cfg.ui_host, cfg.ui_port)
    bus = UIEventBus(
        think_enabled=cfg.ui_think_default,
        wake_word_enabled=cfg.wake_word_enabled,
    )

    window_ref: list[Any] = []
    tray_ref: list[Any] = []

    def _show_window() -> None:
        if window_ref:
            try:
                window_ref[0].show()
                window_ref[0].restore()
            except Exception:
                pass
        if sys.platform == "win32":
            try:
                import win32con
                import win32gui

                hwnd = _resolve_hwnd(window_ref[0] if window_ref else None)
                if hwnd:
                    win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
                    win32gui.SetForegroundWindow(hwnd)
            except Exception:
                pass

    server = HUDServer(bus, host=cfg.ui_host, port=port, on_activate=_show_window)
    stop_signal = threading.Event()
    tid = thread_id or cfg.default_thread_id

    backend_thread = threading.Thread(
        target=lambda: asyncio.run(
            _run_ui_backend(
                cfg,
                bus,
                server,
                thread_id=tid,
                no_tts=no_tts,
                stop_signal=stop_signal,
            )
        ),
        name="velan-hud-backend",
        daemon=True,
    )
    backend_thread.start()

    # Wait until uvicorn accepts connections before opening WebView2 (now starts in ~100ms)
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if probe.connect_ex((cfg.ui_host, port)) == 0:
                break
        time.sleep(0.015)

    def _shutdown_all() -> None:
        stop_signal.set()
        bus.dispatch_command({"type": "shutdown"})
        if tray_ref:
            try:
                tray_ref[0].stop()
            except Exception:
                pass
        if window_ref:
            try:
                window_ref[0].destroy()
            except Exception:
                pass

    tray_menu = pystray.Menu(
        pystray.MenuItem("Show Velan HUD", lambda _icon, _item: _show_window(), default=True),
        pystray.MenuItem(
            "Start Listening",
            lambda _icon, _item: bus.dispatch_command({"type": "control", "action": "start"}),
        ),
        pystray.MenuItem(
            "Pause",
            lambda _icon, _item: bus.dispatch_command({"type": "control", "action": "pause"}),
        ),
        pystray.MenuItem(
            "Continue",
            lambda _icon, _item: bus.dispatch_command({"type": "control", "action": "continue"}),
        ),
        pystray.MenuItem(
            "Stop",
            lambda _icon, _item: bus.dispatch_command({"type": "control", "action": "stop"}),
        ),
        pystray.MenuItem("Quit Velan", lambda _icon, _item: _shutdown_all()),
    )
    tray_icon = pystray.Icon("VelanAI", icon_img, WINDOW_TITLE, tray_menu)
    tray_ref.append(tray_icon)
    threading.Thread(target=tray_icon.run, name="velan-tray", daemon=True).start()

    win = webview.create_window(
        WINDOW_TITLE,
        server.url,
        width=1260,
        height=780,
        min_size=(940, 620),
        background_color="#020a14",
    )
    window_ref.append(win)

    def _apply_taskbar_identity() -> None:
        hwnd = _resolve_hwnd(win)
        if hwnd:
            stamp_window_app_user_model_id(hwnd, icon_path=icon_path)
            if sys.platform == "win32" and icon_path.exists():
                try:
                    import win32con
                    import win32gui

                    for icon_slot, size_px in ((win32con.ICON_SMALL, 16), (win32con.ICON_BIG, 32)):
                        hicon = win32gui.LoadImage(
                            0,
                            str(icon_path),
                            win32con.IMAGE_ICON,
                            size_px,
                            size_px,
                            win32con.LR_LOADFROMFILE,
                        )
                        if hicon:
                            win32gui.SendMessage(hwnd, win32con.WM_SETICON, icon_slot, hicon)
                except Exception:
                    pass

    def _on_shown() -> None:
        _apply_taskbar_identity()

    def _on_closed() -> None:
        stop_signal.set()
        bus.dispatch_command({"type": "shutdown"})
        try:
            tray_icon.stop()
        except Exception:
            pass

    win.events.shown += _on_shown
    win.events.closed += _on_closed

    try:
        webview.start(_apply_taskbar_identity, gui="edgechromium", icon=str(icon_path))
    finally:
        stop_signal.set()
        bus.dispatch_command({"type": "shutdown"})
        try:
            tray_icon.stop()
        except Exception:
            pass
        backend_thread.join(timeout=3.0)

    return 0


def _resolve_hwnd(win: Any) -> int:
    if win is not None:
        try:
            native = getattr(win, "native", None)
            handle = getattr(native, "Handle", None)
            if handle is not None:
                return int(handle.ToInt64())
        except Exception:
            pass
    if sys.platform == "win32":
        try:
            import win32gui

            return int(win32gui.FindWindow(None, WINDOW_TITLE) or 0)
        except Exception:
            pass
    return 0
