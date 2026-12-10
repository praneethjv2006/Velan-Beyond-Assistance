"""Main async entrypoint for Velan (low-latency concurrent startup, streaming voice & text loops)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
import time
from datetime import datetime
from typing import Any, Optional

import httpx
from rich.console import Console
from rich.panel import Panel

from velan.agent.execution import (
    ExecutionController,
    OperationStoppedError,
    ProactiveEventMonitor,
    classify_execution_control,
    get_current_controller,
    parse_and_handle_timer_command,
    parse_proactive_event,
    split_execution_control_prefix,
    use_controller,
)
from velan.agent.graph import VelanAgent
from velan.audio.listener import VoiceListener, extract_wake_command
from velan.config import VelanSettings, get_settings
from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore
from velan.stt.whisper_stt import WhisperSTT
from velan.tts.piper_tts import PiperTTS
from velan.ui.events import UIEventBus, use_ui_bus
from velan.voice.speaker_verifier import SpeakerVerifier

console = Console()


def _setup_logging(settings: VelanSettings) -> None:
    log_file = settings.logs_dir / "velan.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8")],
    )


async def check_ollama_ready(settings: VelanSettings) -> tuple[bool, str]:
    """Verify Ollama is reachable and the configured model is pulled."""
    url = f"{settings.ollama_base_url.rstrip('/')}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            if settings.ollama_model in models:
                return True, f"Ollama ready ({settings.ollama_model})"
            return (
                False,
                f"Ollama is running, but model '{settings.ollama_model}' was not found. "
                f"Installed: {models}. Run: ollama pull {settings.ollama_model}",
            )
    except Exception as exc:
        return False, f"Cannot reach Ollama at {settings.ollama_base_url}: {exc}"


def _is_affirmative(text: str) -> bool:
    tokens = re.findall(r"[a-z']+", text.lower())
    if not tokens:
        return False
    negatives = {"no", "nope", "nah", "cancel", "stop", "never", "not", "don't", "dont", "abort"}
    if any(tok in negatives for tok in tokens):
        return False
    joined = " ".join(tokens)
    if any(phrase in joined for phrase in ("go ahead", "do it")):
        return True
    positives = {"y", "yes", "yeah", "yep", "confirm", "confirmed", "sure", "ok", "okay", "proceed"}
    return any(tok in positives for tok in tokens)


def _is_exit_command(text: str) -> bool:
    t = text.strip().lower().rstrip(".!?")
    return t in {"exit", "quit", "bye", "bye velan", "goodbye", "stop listening", "shut down velan", "sleep velan"}


async def _speak(tts: Optional[PiperTTS], listener: Optional[VoiceListener], text: str) -> None:
    console.print(f"[bold cyan]Velan:[/bold cyan] {text}")
    if tts is None:
        return
    await tts.speak(
        text,
        on_start=(lambda: listener.set_paused(True)) if listener else None,
        on_end=(lambda: listener.set_paused(False)) if listener else None,
    )


def _build_proactive_turn_prompt(source: str, event_text: str) -> str:
    """Format a proactive background event concisely for the agent turn."""
    return (
        f"[Background Event ({source})] {event_text} "
        "Notify the user briefly in one short sentence without calling unrelated tools."
    )


async def _handle_streaming_turn(
    agent: VelanAgent,
    tts: Optional[PiperTTS],
    listener: Optional[VoiceListener],
    user_text: str,
    thread_id: str,
    allow_barge_in: bool = False,
) -> tuple[str, Optional[dict]]:
    """Run agent.stream_user_input overlapped concurrently with Piper sentence playback."""
    ctrl = get_current_controller()
    current_input = user_text

    while True:
        sentence_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

        if tts is None:
            reply, pending, _ = await agent.stream_user_input(
                current_input,
                sentence_queue=sentence_queue,
                thread_id=thread_id,
            )
            if pending is None:
                console.print(f"[bold cyan]Velan:[/bold cyan] {reply}")
            return reply, pending

        tts_task = asyncio.create_task(
            tts.speak_sentence_queue(
                sentence_queue,
                on_start=None if allow_barge_in else ((lambda: listener.set_paused(True)) if listener else None),
                on_end=None if allow_barge_in else ((lambda: listener.set_paused(False)) if listener else None),
            )
        )
        try:
            reply, pending, _ = await agent.stream_user_input(
                current_input,
                sentence_queue=sentence_queue,
                thread_id=thread_id,
            )
        except BaseException:
            sentence_queue.put_nowait(None)
            tts.stop_speaking()
            tts_task.cancel()
            try:
                await tts_task
            except BaseException:
                pass
            raise

        resteer_text: Optional[str] = None
        if pending is None and ctrl is not None:
            while not tts_task.done():
                if ctrl.has_injected_messages():
                    resteer_text = "\n".join(ctrl.drain_injected_messages()).strip()
                    break
                steer_waiter = asyncio.create_task(ctrl.wait_for_steer())
                try:
                    _, pending_tasks = await asyncio.wait(
                        {tts_task, steer_waiter},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                except BaseException:
                    if not steer_waiter.done():
                        steer_waiter.cancel()
                        try:
                            await steer_waiter
                        except BaseException:
                            pass
                    tts.stop_speaking()
                    tts_task.cancel()
                    try:
                        await tts_task
                    except BaseException:
                        pass
                    raise
                if steer_waiter in pending_tasks:
                    steer_waiter.cancel()
                    try:
                        await steer_waiter
                    except BaseException:
                        pass
                if ctrl.has_injected_messages():
                    resteer_text = "\n".join(ctrl.drain_injected_messages()).strip()
                    break
            if not resteer_text and ctrl.has_injected_messages():
                resteer_text = "\n".join(ctrl.drain_injected_messages()).strip()

        if resteer_text:
            tts.stop_speaking()
            if not tts_task.done():
                tts_task.cancel()
                try:
                    await tts_task
                except BaseException:
                    pass
            else:
                try:
                    await tts_task
                except BaseException:
                    pass
            current_input = resteer_text
            continue

        await tts_task
        if pending is None:
            console.print(f"[bold cyan]Velan:[/bold cyan] {reply}")
        return reply, pending


async def run_text_loop(
    agent: VelanAgent,
    tts: Optional[PiperTTS],
    sqlite_store: SQLiteMemoryStore,
    thread_id: str,
    wake_word: str = "velan",
) -> None:
    """Interactive text CLI loop sharing the exact same LangGraph & SQLite state."""
    console.print(
        "[green]Text mode active.[/green] Commands: /facts, /routines, /history, /exit "
        "(type pause/wait, continue, or stop while running)"
    )
    await _speak(tts, None, "Velan online and ready in text mode.")

    controller = ExecutionController(
        on_pause=(lambda: tts.pause_queue()) if tts is not None else None,
        on_resume=(lambda: tts.resume_queue()) if tts is not None else None,
        on_stop=(lambda: tts.stop_speaking()) if tts is not None else None,
    )
    command_queue: asyncio.Queue[Optional[str]] = asyncio.Queue(maxsize=8)
    confirm_queue: asyncio.Queue[Optional[str]] = asyncio.Queue(maxsize=4)
    exit_requested = asyncio.Event()
    awaiting_confirm = False
    controller.bind_idle_queue(command_queue)
    monitor = ProactiveEventMonitor(controller)

    async def _stdin_reader() -> None:
        while not exit_requested.is_set():
            try:
                raw = await asyncio.to_thread(input, "")
            except (EOFError, KeyboardInterrupt):
                exit_requested.set()
                await command_queue.put(None)
                if awaiting_confirm:
                    await confirm_queue.put(None)
                break

            line = raw.strip()
            if not line:
                if not controller.is_active and not awaiting_confirm:
                    console.print("\nYou> ", end="")
                continue

            if line.lower() in {"/exit", "/quit", "exit", "quit"}:
                exit_requested.set()
                if controller.is_active:
                    controller.stop()
                await command_queue.put(None)
                if awaiting_confirm:
                    await confirm_queue.put("no")
                break

            if awaiting_confirm:
                ctrl, _ = classify_execution_control(line, wake_word)
                if ctrl == "pause":
                    if controller.pause():
                        console.print("[yellow][paused][/yellow] Type 'continue' to resume or 'stop' to cancel.")
                    continue
                if ctrl == "resume":
                    if controller.resume():
                        console.print("[green][continuing][/green]")
                        await confirm_queue.put("__VELAN_RESUMED__")
                    continue
                if ctrl == "stop":
                    controller.stop()
                    await confirm_queue.put("no")
                    continue
                if controller.is_paused:
                    console.print("[yellow]Paused. Type 'continue' to resume or 'stop' to cancel.[/yellow]")
                    continue
                await confirm_queue.put(line)
                continue

            if controller.is_active:
                ctrl, _, inline_remainder = split_execution_control_prefix(line, wake_word)
                if ctrl == "pause" and not inline_remainder:
                    if controller.pause():
                        console.print(
                            "[yellow][paused][/yellow] Type new input, 'continue' to resume, or 'stop' to cancel."
                        )
                    continue
                if ctrl == "pause" and inline_remainder:
                    if tts is not None:
                        tts.interrupt_current_output()
                    if controller.inject_message(inline_remainder):
                        console.print(f"[bold green]You (live):[/bold green] {inline_remainder}")
                    if controller.is_paused:
                        controller.resume()
                    continue
                if ctrl == "resume":
                    if controller.resume():
                        console.print("[green][continuing][/green]")
                    continue
                if ctrl == "stop":
                    console.print("[red][stopping][/red]")
                    while not command_queue.empty():
                        try:
                            command_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                    controller.stop()
                    continue
                if tts is not None:
                    tts.interrupt_current_output()
                if controller.inject_message(line):
                    console.print(f"[bold green]You (live):[/bold green] {line}")
                    if controller.is_paused:
                        controller.resume()
                else:
                    await command_queue.put(line)
                    console.print(f"[dim][queued]: {line}[/dim]")
                continue

            ctrl, had_ww, inline_remainder = split_execution_control_prefix(line, wake_word)
            if ctrl == "pause" and inline_remainder:
                await command_queue.put(inline_remainder)
                continue
            if ctrl is not None and had_ww:
                await _speak(tts, None, "Nothing is running right now.")
                console.print("\nYou> ", end="")
                continue

            await command_queue.put(line)

    reader_task = asyncio.create_task(_stdin_reader())
    monitor_task = asyncio.create_task(monitor.run(exit_requested))
    try:
        console.print("\nYou> ", end="")
        while True:
            user_text = await command_queue.get()
            if user_text is None:
                if exit_requested.is_set():
                    break
                continue

            proactive = parse_proactive_event(user_text)
            if proactive is not None:
                source, event_text = proactive
                console.print(f"\n[bold yellow][event ({source})][/bold yellow] {event_text}")
                turn_input = _build_proactive_turn_prompt(source, event_text)
            else:
                if user_text.lower() == "/facts":
                    facts = await sqlite_store.search_facts("", limit=20)
                    if not facts:
                        console.print("[dim]No long-term facts stored yet.[/dim]")
                    else:
                        for f in facts:
                            console.print(f"- [bold]{f['key']}[/bold]: {f['value']} ({f['category']})")
                    console.print("\nYou> ", end="")
                    continue
                if user_text.lower() == "/routines":
                    routines = await sqlite_store.list_routines()
                    if not routines:
                        console.print("[dim]No saved routines yet.[/dim]")
                    else:
                        for r in routines:
                            seq = " -> ".join(s.get("tool", "?") for s in (r.get("steps") or []))
                            console.print(f"- [bold]{r['trigger']}[/bold]: {seq} (used {r.get('use_count', 0)}x)")
                    console.print("\nYou> ", end="")
                    continue
                if user_text.lower() == "/history":
                    turns = await sqlite_store.get_recent_turns(thread_id, limit=12)
                    for t in turns:
                        console.print(f"[dim]{t['created_at']}[/dim] [bold]{t['role']}:[/bold] {t['content']}")
                    console.print("\nYou> ", end="")
                    continue

                timer_reply = parse_and_handle_timer_command(user_text, controller)
                if timer_reply is not None:
                    await _speak(tts, None, timer_reply)
                    console.print("\nYou> ", end="")
                    continue
                turn_input = user_text

            async def _run_text_turn() -> tuple[str, Optional[dict]]:
                with use_controller(controller):
                    return await _handle_streaming_turn(agent, tts, None, turn_input, thread_id)

            op_task = asyncio.create_task(_run_text_turn())
            controller.begin(op_task)
            console.print("[dim][listening — type pause/wait, continue, or stop][/dim]")
            try:
                reply, pending = await op_task
                while pending is not None:
                    await _speak(tts, None, reply)
                    awaiting_confirm = True
                    controller.set_awaiting_confirmation(True)
                    console.print("Confirm [y/N]> ", end="")
                    while True:
                        ans = await confirm_queue.get()
                        if ans == "__VELAN_RESUMED__":
                            console.print("Confirm [y/N]> ", end="")
                            continue
                        break
                    awaiting_confirm = False
                    controller.set_awaiting_confirmation(False)
                    approved = _is_affirmative(ans) if ans is not None else False

                    async def _run_text_confirm() -> tuple[str, Optional[dict]]:
                        with use_controller(controller):
                            return await agent.resume_confirmation(approved, thread_id=thread_id)

                    confirm_task = asyncio.create_task(_run_text_confirm())
                    controller.set_task(confirm_task)
                    reply, pending = await confirm_task
                    if pending is None:
                        await _speak(tts, None, reply)
            except (OperationStoppedError, asyncio.CancelledError):
                awaiting_confirm = False
                controller.set_awaiting_confirmation(False)
                await agent.cleanup_stopped_turn(thread_id)
                if not exit_requested.is_set() or controller.is_stopping:
                    await _speak(tts, None, "Stopped.")
            finally:
                awaiting_confirm = False
                controller.set_awaiting_confirmation(False)
                controller.finish()

            if exit_requested.is_set() and command_queue.empty():
                break
            if not exit_requested.is_set():
                console.print("\nYou> ", end="")

        if exit_requested.is_set():
            await _speak(tts, None, "Goodbye.")
    finally:
        exit_requested.set()
        controller.cancel_all_timers()
        for bg_task in (monitor_task, reader_task):
            if not bg_task.done():
                bg_task.cancel()
                try:
                    await bg_task
                except BaseException:
                    pass


_CHAT_INPUT_PREFIX = "__VELAN_CHAT__::"


async def run_voice_loop(
    settings: VelanSettings,
    agent: VelanAgent,
    stt: WhisperSTT,
    tts: Optional[PiperTTS],
    listener: VoiceListener,
    thread_id: str,
    verifier: Optional[SpeakerVerifier] = None,
    ui_bus: Optional[UIEventBus] = None,
    external_exit: Optional[asyncio.Event] = None,
) -> None:
    """Continuous hands-free voice loop with background listening during operations (pause/continue/stop)."""
    mic_available = True
    try:
        await listener.start()
    except Exception as exc:
        mic_available = False
        logging.warning("Microphone unavailable (%s); continuing in chat mode.", exc)

    wake_hint = (
        f"Say '{settings.wake_word}' to talk."
        if settings.wake_word_enabled
        else "Continuous listening enabled (no wake word required)."
    )
    console.print(
        f"[green]Voice mode active.[/green] {wake_hint} "
        "Say 'pause'/'wait', 'continue', or 'stop' anytime. Press Ctrl+C to exit."
    )
    if ui_bus is not None:
        ui_bus.bind_loop(asyncio.get_running_loop())
        if hasattr(agent, "sqlite_store") and agent.sqlite_store is not None:
            try:
                past_turns = await agent.sqlite_store.get_recent_turns(thread_id, limit=50)
                ui_bus.seed_history(past_turns)
            except Exception as exc:
                logging.debug("Failed seeding HUD history: %s", exc)
        ui_bus.update_state(
            status="listening" if mic_available else "idle",
            detail="Velan online. Ready when you are." if mic_available else "No microphone found — Chat mode active",
            input_mode="both" if mic_available else "chat",
            mic_active=mic_available,
            tts_enabled=tts is not None,
            wake_word_enabled=settings.wake_word_enabled,
        )
    else:
        await _speak(tts, listener if mic_available else None, "Velan online. Ready when you are.")

    controller = ExecutionController(
        on_pause=(lambda: tts.pause_queue()) if tts is not None else None,
        on_resume=(lambda: tts.resume_queue()) if tts is not None else None,
        on_stop=(lambda: tts.stop_speaking()) if tts is not None else None,
    )
    command_queue: asyncio.Queue[Optional[str]] = asyncio.Queue(maxsize=8)
    confirm_queue: asyncio.Queue[str] = asyncio.Queue(maxsize=4)
    exit_requested = asyncio.Event()
    speak_lock = asyncio.Lock()
    awaiting_confirm = False
    mic_enabled = mic_available
    tts_enabled = tts is not None
    input_mode = "both" if mic_available else "chat"
    follow_up_until = 0.0
    stopped_reset_task: Optional[asyncio.Task[Any]] = None
    controller.bind_idle_queue(command_queue)
    monitor = ProactiveEventMonitor(controller)

    def _cancel_stopped_reset() -> None:
        nonlocal stopped_reset_task
        if stopped_reset_task is not None and not stopped_reset_task.done():
            stopped_reset_task.cancel()
        stopped_reset_task = None

    def _ui_sync(status: Optional[str] = None, detail: Optional[str] = None, **extra: Any) -> None:
        if ui_bus is None:
            return
        updates: dict[str, Any] = dict(extra)
        if status is not None:
            updates["status"] = status
        if detail is not None:
            updates["detail"] = detail
        if updates:
            ui_bus.update_state(**updates)

    def _voice_note(text: str, kind: str = "warn") -> None:
        if ui_bus is not None:
            ui_bus.publish_voice_notice(text, kind=kind)

    def _schedule_idle_after_stop() -> None:
        nonlocal stopped_reset_task
        _cancel_stopped_reset()
        if ui_bus is None:
            return

        async def _reset() -> None:
            await asyncio.sleep(1.8)
            if not controller.is_active and not exit_requested.is_set():
                _ui_sync(
                    "listening" if mic_enabled else "idle",
                    "Ready — Voice & Chat" if mic_enabled else "Ready — Chat mode",
                    awaiting_confirm=False,
                    confirm_prompt="",
                )

        stopped_reset_task = asyncio.create_task(_reset())

    def _handle_ui_command(payload: dict[str, Any]) -> None:
        nonlocal mic_enabled, tts_enabled, input_mode, follow_up_until
        kind = str(payload.get("type", "")).strip().lower()
        if kind == "shutdown":
            exit_requested.set()
            controller.stop()
            try:
                command_queue.put_nowait(None)
            except asyncio.QueueFull:
                pass
            if awaiting_confirm:
                try:
                    confirm_queue.put_nowait("no")
                except asyncio.QueueFull:
                    pass
            return

        if kind == "toggle_think":
            if ui_bus is not None:
                ui_bus.update_state(think_enabled=bool(payload.get("enabled", True)))
            return

        if kind == "toggle_wake_word":
            settings.wake_word_enabled = bool(payload.get("enabled", True))
            _ui_sync(wake_word_enabled=settings.wake_word_enabled)
            return

        if kind == "toggle_tts":
            tts_enabled = bool(payload.get("enabled", True)) and (tts is not None)
            if not tts_enabled and tts is not None:
                tts.stop_speaking()
            _ui_sync(tts_enabled=tts_enabled)
            return

        if kind == "set_input_mode":
            mode = str(payload.get("mode", "both")).strip().lower()
            if mode not in {"both", "chat", "voice"}:
                mode = "both"
            if mode in {"both", "voice"} and not mic_available:
                _voice_note("Microphone hardware is unavailable; staying in Chat mode.", kind="warn")
                _ui_sync(input_mode="chat", mic_active=False)
                return
            input_mode = mode
            if mode == "chat":
                mic_enabled = False
                listener.set_paused(True)
                if not controller.is_active:
                    _ui_sync("idle", "Chat mode active (mic muted)", input_mode="chat", mic_active=False)
                else:
                    _ui_sync(input_mode="chat", mic_active=False)
            else:
                mic_enabled = True
                listener.set_paused(False)
                if not controller.is_active:
                    _ui_sync(
                        "listening",
                        "Voice & Chat active" if mode == "both" else "Voice active",
                        input_mode=mode,
                        mic_active=True,
                    )
                else:
                    _ui_sync(input_mode=mode, mic_active=True)
            return

        if kind == "confirm":
            if awaiting_confirm:
                ans = "yes" if payload.get("approved") else "no"
                try:
                    confirm_queue.put_nowait(ans)
                except asyncio.QueueFull:
                    pass
            return

        if kind == "submit_text":
            txt = str(payload.get("text", "")).strip()
            if not txt:
                return
            _cancel_stopped_reset()
            if awaiting_confirm:
                try:
                    confirm_queue.put_nowait(txt)
                except asyncio.QueueFull:
                    pass
                return
            if controller.is_active:
                if tts is not None:
                    tts.interrupt_current_output()
                if controller.inject_message(txt):
                    if ui_bus is not None:
                        ui_bus.publish("user_message", text=txt, input_mode="chat")
                    if controller.is_paused:
                        controller.resume()
                    _ui_sync("running", "Running with live chat input...")
                else:
                    try:
                        command_queue.put_nowait(f"{_CHAT_INPUT_PREFIX}{txt}")
                    except asyncio.QueueFull:
                        pass
                return
            try:
                command_queue.put_nowait(f"{_CHAT_INPUT_PREFIX}{txt}")
            except asyncio.QueueFull:
                pass
            return

        if kind == "control":
            action = str(payload.get("action", "")).strip().lower()
            _cancel_stopped_reset()
            if action == "start":
                if mic_available:
                    mic_enabled = True
                    listener.set_paused(False)
                    if input_mode == "chat":
                        input_mode = "both"
                follow_up_until = time.monotonic() + settings.follow_up_window_s
                if controller.is_paused:
                    controller.resume()
                    if awaiting_confirm:
                        try:
                            confirm_queue.put_nowait("__VELAN_RESUMED__")
                        except asyncio.QueueFull:
                            pass
                    _ui_sync("running", "Resumed", mic_active=mic_enabled, input_mode=input_mode)
                elif not controller.is_active:
                    _ui_sync(
                        "listening" if mic_enabled else "idle",
                        "Listening — speak or type now" if mic_enabled else "Chat ready — type below",
                        mic_active=mic_enabled,
                        input_mode=input_mode,
                    )
            elif action == "pause":
                if controller.is_active:
                    if controller.pause():
                        _ui_sync("paused", "Paused — click Continue or say 'continue'")
                else:
                    mic_enabled = False
                    listener.set_paused(True)
                    _ui_sync("idle", "Mic paused — click Start or use Chat", mic_active=False)
            elif action == "continue":
                if controller.is_paused:
                    controller.resume()
                    if awaiting_confirm:
                        try:
                            confirm_queue.put_nowait("__VELAN_RESUMED__")
                        except asyncio.QueueFull:
                            pass
                    _ui_sync("running", "Continuing execution...")
                elif not mic_enabled and mic_available:
                    mic_enabled = True
                    listener.set_paused(False)
                    if input_mode == "chat":
                        input_mode = "both"
                    _ui_sync("listening", "Listening", mic_active=True, input_mode=input_mode)
            elif action == "stop":
                while not command_queue.empty():
                    try:
                        command_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                controller.stop()
                if awaiting_confirm:
                    try:
                        confirm_queue.put_nowait("no")
                    except asyncio.QueueFull:
                        pass
                _ui_sync("stopped", "Stopped by user")

    if ui_bus is not None:
        ui_bus.set_control_handler(_handle_ui_command)
        _ui_sync(
            "listening" if mic_enabled else "idle",
            "Ready — Voice & Chat" if mic_enabled else "Ready — Chat mode",
            mic_active=mic_enabled,
            input_mode=input_mode,
            tts_enabled=tts_enabled,
        )

    greeting_task: Optional[asyncio.Task[Any]] = None

    async def _speak_locked(text: str) -> None:
        active_tts = tts if tts_enabled else None
        async with speak_lock:
            await _speak(active_tts, listener if mic_available else None, text)

    if ui_bus is not None and tts is not None:
        greeting_task = asyncio.create_task(_speak_locked("Velan online. Ready when you are."))

    async def _voice_listener_task() -> None:
        nonlocal follow_up_until
        while not exit_requested.is_set():
            if not mic_enabled:
                await asyncio.sleep(0.1)
                continue
            if not controller.is_active and not awaiting_confirm:
                status_label = "follow-up" if time.monotonic() < follow_up_until else "listening"
                console.print(f"[dim][{status_label}][/dim]", end="\r")

            wav_bytes = await listener.listen_utterance(timeout=0.5)
            if wav_bytes is None:
                continue

            if verifier is not None and verifier.is_enrolled:
                barge_in = bool(tts is not None and tts.is_speaking)
                is_owner, sim = await verifier.verify_wav_bytes_async(wav_bytes, barge_in=barge_in)
                if not is_owner:
                    if sim > 0.0:
                        console.print(f"[dim]Ignored non-owner voice (sim={sim:.2f})[/dim]")
                        note = f"Owner voice not detected (sim={sim:.2f}, need {settings.speaker_similarity_threshold:.2f})"
                    else:
                        note = "Owner voice not detected (speech too short/unclear)"
                    _voice_note(note, kind="warn")
                    if not controller.is_active:
                        _ui_sync("listening" if mic_enabled else "idle", note)
                    continue

            if not controller.is_active:
                console.print("[yellow][transcribing][/yellow]   ", end="\r")
                _ui_sync("verifying", "Transcribing voice...")
            try:
                transcript = await stt.transcribe_wav_bytes(wav_bytes)
            except Exception as exc:
                logging.exception("STT error: %s", exc)
                if not controller.is_active:
                    _ui_sync("listening" if mic_enabled else "idle", "Ready")
                continue

            if not transcript:
                if not controller.is_active:
                    _ui_sync("listening" if mic_enabled else "idle", "Ready")
                continue

            in_follow_up = time.monotonic() < follow_up_until
            ctrl, had_ww, inline_remainder = split_execution_control_prefix(transcript, settings.wake_word)

            # Check explicit exit commands first
            triggered_ww, ww_remainder = extract_wake_command(transcript, settings.wake_word)
            if tts is not None and tts.is_likely_echo(transcript) and ctrl is None and not triggered_ww:
                console.print(f"[dim]Ignored TTS echo: {transcript}[/dim]")
                _voice_note(f"Ignored TTS echo: {transcript}", kind="info")
                continue
            exit_candidate = ww_remainder if triggered_ww else transcript
            if _is_exit_command(transcript) or (triggered_ww and _is_exit_command(exit_candidate)):
                if controller.is_active or not settings.wake_word_enabled or in_follow_up or triggered_ww:
                    console.print(f"\n[bold green]You:[/bold green] {transcript}")
                    exit_requested.set()
                    controller.stop()
                    await command_queue.put(None)
                    if awaiting_confirm:
                        await confirm_queue.put("no")
                    break

            # 1) Active confirmation prompt
            if awaiting_confirm:
                if ctrl == "pause":
                    if controller.pause():
                        console.print(f"\n[bold yellow][paused][/bold yellow] ({transcript})")
                        _ui_sync("paused", "Paused confirmation")
                        await _speak_locked("Paused. Say continue when ready, or stop to cancel.")
                    continue
                if ctrl == "resume":
                    if controller.is_paused:
                        console.print(f"\n[bold green][continuing][/bold green] ({transcript})")
                        controller.resume()
                        _ui_sync("awaiting_confirm", "Waiting for confirmation")
                        await confirm_queue.put("__VELAN_RESUMED__")
                    continue
                if ctrl == "stop":
                    console.print(f"\n[bold red][stopping][/bold red] ({transcript})")
                    _ui_sync("stopped", "Cancelled")
                    controller.stop()
                    await confirm_queue.put("no")
                    continue
                if controller.is_paused:
                    if not settings.wake_word_enabled or had_ww or triggered_ww:
                        await _speak_locked("Paused. Say continue to resume, or stop to cancel.")
                    continue
                await confirm_queue.put(transcript)
                continue

            # 2) Operation currently running or paused -> listen for pause/continue/stop or live correction
            if controller.is_active:
                if ctrl == "pause" and not inline_remainder:
                    if controller.pause():
                        console.print(
                            f"\n[bold yellow][paused][/bold yellow] ({transcript}) — say new input, 'continue', or 'stop'"
                        )
                        _ui_sync("paused", "Paused by voice")
                    continue
                if ctrl == "pause" and inline_remainder:
                    if tts is not None:
                        tts.interrupt_current_output()
                    if controller.inject_message(inline_remainder):
                        console.print(f"\n[bold green]You (live):[/bold green] {inline_remainder}")
                        if ui_bus is not None:
                            ui_bus.publish("user_message", text=inline_remainder, input_mode="voice")
                        if controller.is_paused:
                            controller.resume()
                        _ui_sync("running", "Re-steering with new voice input...")
                    else:
                        try:
                            command_queue.put_nowait(inline_remainder)
                            console.print(f"\n[dim][queued]: {inline_remainder}[/dim]")
                        except asyncio.QueueFull:
                            console.print("[yellow]Command queue full; ignoring.[/yellow]")
                    continue
                if ctrl == "resume":
                    if controller.is_paused:
                        console.print(f"\n[bold green][continuing][/bold green] ({transcript})")
                        controller.resume()
                        _voice_note("Voice command: continue", kind="ok")
                        _ui_sync("running", "Continuing...")
                    continue
                if ctrl == "stop":
                    console.print(f"\n[bold red][stopping][/bold red] ({transcript})")
                    _voice_note("Voice command: stop", kind="warn")
                    _ui_sync("stopped", "Stopped by voice")
                    while not command_queue.empty():
                        try:
                            command_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                    controller.stop()
                    continue

                # Non-control speech while agent is running or paused -> stop stale speech & send to LLM
                cmd_text = ww_remainder if (triggered_ww and ww_remainder) else transcript
                if cmd_text:
                    if tts is not None:
                        tts.interrupt_current_output()
                    if controller.inject_message(cmd_text):
                        console.print(f"\n[bold green]You (live):[/bold green] {cmd_text}")
                        if ui_bus is not None:
                            ui_bus.publish("user_message", text=cmd_text, input_mode="voice")
                        if controller.is_paused:
                            controller.resume()
                        _ui_sync("running", "Processing live voice input...")
                    else:
                        try:
                            command_queue.put_nowait(cmd_text)
                            console.print(f"\n[dim][queued]: {cmd_text}[/dim]")
                        except asyncio.QueueFull:
                            console.print("[yellow]Command queue full; ignoring.[/yellow]")
                continue

            # 3) Idle state
            if ctrl == "pause" and inline_remainder and (
                not settings.wake_word_enabled or in_follow_up or had_ww or triggered_ww
            ):
                await command_queue.put(inline_remainder)
                continue
            if ctrl is not None and had_ww:
                console.print(f"\n[bold green]You:[/bold green] {transcript}")
                await _speak_locked("Nothing is running right now.")
                follow_up_until = time.monotonic() + settings.follow_up_window_s
                continue

            command_text = transcript
            if settings.wake_word_enabled and not in_follow_up:
                if not triggered_ww:
                    console.print(
                        f"[dim]Heard (ignored - say '{settings.wake_word}' first, or run with -NoWakeWord): "
                        f"{transcript}[/dim]"
                    )
                    note = f"Say '{settings.wake_word}' first — heard: \"{transcript}\""
                    _voice_note(note, kind="info")
                    _ui_sync("listening" if mic_enabled else "idle", note)
                    continue
                if not ww_remainder:
                    _voice_note("Wake word recognized!", kind="ok")
                    _ui_sync("speaking", "Yes?")
                    await _speak_locked("Yes?")
                    follow_up_until = time.monotonic() + settings.follow_up_window_s
                    _ui_sync("listening" if mic_enabled else "idle", "Follow-up listening...")
                    continue
                command_text = ww_remainder

            if _is_exit_command(command_text):
                console.print(f"\n[bold green]You:[/bold green] {command_text}")
                exit_requested.set()
                await command_queue.put(None)
                break

            _voice_note(f"Heard: {command_text}", kind="ok")
            await command_queue.put(command_text)

    async def _external_exit_watcher() -> None:
        if external_exit is None:
            return
        await external_exit.wait()
        exit_requested.set()
        controller.stop()
        try:
            command_queue.put_nowait(None)
        except asyncio.QueueFull:
            pass

    listener_task = asyncio.create_task(_voice_listener_task())
    monitor_task = asyncio.create_task(monitor.run(exit_requested))
    exit_watch_task = asyncio.create_task(_external_exit_watcher())
    try:
        while True:
            raw_item = await command_queue.get()
            if raw_item is None:
                if exit_requested.is_set():
                    break
                continue

            _cancel_stopped_reset()
            if raw_item.startswith(_CHAT_INPUT_PREFIX):
                input_source = "chat"
                command_text = raw_item[len(_CHAT_INPUT_PREFIX) :]
            else:
                input_source = "voice"
                command_text = raw_item

            proactive = parse_proactive_event(command_text)
            if proactive is not None:
                source, event_text = proactive
                console.print(f"\n[bold yellow][event ({source})][/bold yellow] {event_text}")
                if ui_bus is not None:
                    ui_bus.publish("proactive_event", source=source, text=event_text)
                _ui_sync("running", f"Background event: {source}")
                turn_input = _build_proactive_turn_prompt(source, event_text)
            else:
                console.print(f"\n[bold green]You ({input_source}):[/bold green] {command_text}")
                if ui_bus is not None:
                    ui_bus.publish("user_message", text=command_text, input_mode=input_source)
                timer_reply = parse_and_handle_timer_command(command_text, controller)
                if timer_reply is not None:
                    _ui_sync("speaking" if tts_enabled else "running", timer_reply)
                    if ui_bus is not None:
                        ui_bus.publish("assistant_message", text=timer_reply)
                    await _speak_locked(timer_reply)
                    follow_up_until = time.monotonic() + settings.follow_up_window_s
                    _ui_sync("listening" if mic_enabled else "idle", "Ready")
                    continue
                console.print("[magenta][thinking][/magenta]")
                _ui_sync("running", "Running...")
                turn_input = command_text

            async def _run_voice_turn() -> tuple[str, Optional[dict]]:
                active_tts = tts if tts_enabled else None
                active_listener = listener if mic_available else None
                with use_controller(controller), use_ui_bus(ui_bus):
                    return await _handle_streaming_turn(
                        agent, active_tts, active_listener, turn_input, thread_id, allow_barge_in=True
                    )

            op_task = asyncio.create_task(_run_voice_turn())
            controller.begin(op_task)
            was_stopped = False
            try:
                reply, pending = await op_task

                while pending is not None:
                    _ui_sync(
                        "awaiting_confirm",
                        "Confirmation required",
                        awaiting_confirm=True,
                        confirm_prompt=reply,
                    )
                    await _speak_locked(reply)
                    console.print("[bold yellow][awaiting owner voice confirmation: say yes or no][/bold yellow]")
                    awaiting_confirm = True
                    controller.set_awaiting_confirmation(True)
                    confirm_text: Optional[str] = None
                    while True:
                        if controller.is_paused:
                            await asyncio.sleep(0.1)
                            continue
                        try:
                            candidate = await asyncio.wait_for(confirm_queue.get(), timeout=12.0)
                        except asyncio.TimeoutError:
                            if controller.is_paused:
                                continue
                            break
                        if candidate == "__VELAN_RESUMED__":
                            continue
                        confirm_text = candidate
                        break
                    awaiting_confirm = False
                    controller.set_awaiting_confirmation(False)
                    _ui_sync(awaiting_confirm=False, confirm_prompt="")

                    if confirm_text is None:
                        approved = False
                    else:
                        console.print(f"[bold green]You (confirm):[/bold green] {confirm_text}")
                        approved = _is_affirmative(confirm_text)

                    _ui_sync("running" if approved else "stopped", "Executing..." if approved else "Cancelled")

                    async def _run_voice_confirm() -> tuple[str, Optional[dict]]:
                        with use_controller(controller), use_ui_bus(ui_bus):
                            return await agent.resume_confirmation(approved, thread_id=thread_id)

                    confirm_task = asyncio.create_task(_run_voice_confirm())
                    controller.set_task(confirm_task)
                    reply, pending = await confirm_task
                    if pending is None:
                        _ui_sync("speaking" if tts_enabled else "running", "Responding...")
                        await _speak_locked(reply)
            except (OperationStoppedError, asyncio.CancelledError):
                was_stopped = True
                awaiting_confirm = False
                controller.set_awaiting_confirmation(False)
                _ui_sync("stopped", "Stopped", awaiting_confirm=False, confirm_prompt="")
                await agent.cleanup_stopped_turn(thread_id)
                if not exit_requested.is_set():
                    if ui_bus is not None:
                        ui_bus.publish("assistant_message", text="Stopped.")
                    await _speak_locked("Stopped.")
            finally:
                awaiting_confirm = False
                controller.set_awaiting_confirmation(False)
                controller.finish()
                if not exit_requested.is_set():
                    if was_stopped:
                        _schedule_idle_after_stop()
                    else:
                        _ui_sync(
                            "listening" if mic_enabled else "idle",
                            "Ready",
                            awaiting_confirm=False,
                            confirm_prompt="",
                        )

            follow_up_until = time.monotonic() + settings.follow_up_window_s
            if exit_requested.is_set() and command_queue.empty():
                break

        if exit_requested.is_set() and (external_exit is None or not external_exit.is_set()):
            await _speak_locked("Shutting down. Goodbye.")
    finally:
        exit_requested.set()
        _cancel_stopped_reset()
        controller.cancel_all_timers()
        controller.stop()
        for bg_task in (greeting_task, exit_watch_task, monitor_task, listener_task):
            if bg_task is not None and not bg_task.done():
                bg_task.cancel()
                try:
                    await bg_task
                except BaseException:
                    pass
        if mic_available:
            await listener.stop()


async def async_main(args: argparse.Namespace) -> int:
    if getattr(args, "enroll_voice", False):
        from velan.voice.enroll_voice import main as enroll_main

        await asyncio.to_thread(enroll_main)
        return 0

    settings = get_settings()
    _setup_logging(settings)

    if args.no_wake_word:
        settings.wake_word_enabled = False
    if getattr(args, "no_speaker_verify", False):
        settings.speaker_verify_enabled = False

    thread_id = args.thread
    if args.new_session:
        thread_id = f"velan-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    console.print(
        Panel.fit(
            f"[bold cyan]VELAN Local AI Assistant[/bold cyan]\n"
            f"LLM: {settings.ollama_model} | "
            f"STT: {settings.moonshine_model_dir.name if settings.stt_backend == 'moonshine' and settings.moonshine_model_dir.exists() else f'{settings.whisper_model_path.name} ({settings.whisper_mode})'} | "
            f"TTS: {settings.piper_model_path.name}\n"
            f"Thread: {thread_id} | Mode: {args.mode}",
            border_style="cyan",
        )
    )

    ok_ollama, msg_ollama = await check_ollama_ready(settings)
    if not ok_ollama:
        console.print(f"[bold red]Preflight Warning:[/bold red] {msg_ollama}")
        return 1
    console.print(f"[green]✓[/green] {msg_ollama}")

    sqlite_store = SQLiteMemoryStore(settings.memory_db_path)
    semantic_store = SemanticMemoryStore(settings.chroma_dir, enabled=settings.enable_semantic_memory)
    agent = VelanAgent(settings, sqlite_store, semantic_store)

    stt: Optional[WhisperSTT] = WhisperSTT(settings) if args.mode == "voice" else None
    tts: Optional[PiperTTS] = None
    verifier: Optional[SpeakerVerifier] = None

    async def _load_tts() -> Optional[PiperTTS]:
        if args.no_tts:
            return None
        return await asyncio.to_thread(PiperTTS, settings)

    async def _load_verifier() -> Optional[SpeakerVerifier]:
        if args.mode != "voice" or not settings.speaker_verify_enabled:
            return None
        if not settings.speaker_model_path.exists():
            return None

        def _init_sync() -> SpeakerVerifier:
            v = SpeakerVerifier(settings)
            v.ensure_enrolled()
            return v

        return await asyncio.to_thread(_init_sync)

    # Concurrent startup: initialize SQLite/LangGraph, start whisper-server, load Piper, speaker verifier, and warm Ollama
    init_tasks: list[asyncio.Future | asyncio.Task | Any] = [
        agent.initialize(),
        _load_tts(),
        _load_verifier(),
        agent.warmup(),
    ]
    if stt is not None:
        init_tasks.append(stt.start())

    results = await asyncio.gather(*init_tasks)
    tts = results[1]
    verifier = results[2]

    if tts is not None:
        console.print(f"[green]✓[/green] Piper TTS ready ({settings.piper_model_path.name})")
    if stt is not None:
        if stt._moonshine_ready:
            stt_kind = f"Moonshine v2 real-time ({settings.moonshine_model_dir.name})"
        else:
            stt_kind = f"{settings.whisper_model_path.name}, {'whisper-server warm' if stt._server_ready else 'whisper-cli'}"
        console.print(f"[green]✓[/green] STT ready ({stt_kind})")
    if verifier is not None:
        if verifier.is_enrolled:
            console.print(
                f"[green]✓[/green] Speaker verification active (threshold={settings.speaker_similarity_threshold:.2f})"
            )
        else:
            console.print(
                "[yellow]![/yellow] Speaker verification enabled, but no voiceprint found. "
                "Run `python -m velan.voice.enroll_voice` to enroll."
            )

    try:
        if args.mode == "text":
            await run_text_loop(agent, tts, sqlite_store, thread_id, wake_word=settings.wake_word)
        else:
            assert stt is not None
            listener = VoiceListener(settings)
            await run_voice_loop(settings, agent, stt, tts, listener, thread_id, verifier=verifier)
    finally:
        if tts is not None:
            tts.stop_speaking()
        if stt is not None:
            await stt.stop()
        await agent.close()

    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Velan local voice-controlled AI assistant")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--mode", choices=["voice", "text", "ui"], default="voice", help="Interaction mode")
    mode_group.add_argument("--voice", action="store_const", const="voice", dest="mode", help="Use voice input mode")
    mode_group.add_argument("--text", action="store_const", const="text", dest="mode", help="Use text input mode")
    mode_group.add_argument("--ui", action="store_const", const="ui", dest="mode", help="Launch standalone Desktop HUD app")
    parser.add_argument("--no-wake-word", action="store_true", help="Listen continuously without wake word")
    parser.add_argument("--no-speaker-verify", action="store_true", help="Disable owner-only speaker verification")
    parser.add_argument("--enroll-voice", action="store_true", help="Record enrollment samples and build voiceprint")
    parser.add_argument("--no-tts", action="store_true", help="Disable Piper voice output")
    parser.add_argument("--thread", default="velan-main", help="SQLite conversation thread ID")
    parser.add_argument("--new-session", action="store_true", help="Start a fresh conversation thread ID")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.mode == "ui":
        from velan.ui.desktop_app import launch_desktop_hud

        tid = args.thread
        if args.new_session:
            tid = f"velan-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        code = launch_desktop_hud(
            no_wake_word=args.no_wake_word,
            no_speaker_verify=args.no_speaker_verify,
            no_tts=args.no_tts,
            thread_id=tid,
        )
        sys.exit(code)

    try:
        code = asyncio.run(async_main(args))
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user. Exiting.[/yellow]")
        code = 0
    sys.exit(code)


if __name__ == "__main__":
    main()
