"""Main async entrypoint for Velan (low-latency concurrent startup, streaming voice & text loops)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
import time
from datetime import datetime
from typing import Optional

import httpx
from rich.console import Console
from rich.panel import Panel

from velan.agent.graph import VelanAgent
from velan.audio.listener import VoiceListener, extract_wake_command
from velan.config import VelanSettings, get_settings
from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore
from velan.stt.whisper_stt import WhisperSTT
from velan.tts.piper_tts import PiperTTS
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


async def _handle_streaming_turn(
    agent: VelanAgent,
    tts: Optional[PiperTTS],
    listener: Optional[VoiceListener],
    user_text: str,
    thread_id: str,
) -> tuple[str, Optional[dict]]:
    """Run agent.stream_user_input overlapped concurrently with Piper sentence playback."""
    sentence_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

    if tts is None:
        reply, pending, _ = await agent.stream_user_input(
            user_text,
            sentence_queue=sentence_queue,
            thread_id=thread_id,
        )
        if pending is None:
            console.print(f"[bold cyan]Velan:[/bold cyan] {reply}")
        return reply, pending

    tts_task = asyncio.create_task(
        tts.speak_sentence_queue(
            sentence_queue,
            on_start=(lambda: listener.set_paused(True)) if listener else None,
            on_end=(lambda: listener.set_paused(False)) if listener else None,
        )
    )
    try:
        reply, pending, _ = await agent.stream_user_input(
            user_text,
            sentence_queue=sentence_queue,
            thread_id=thread_id,
        )
    except Exception:
        await sentence_queue.put(None)
        await tts_task
        raise

    await tts_task
    if pending is None:
        console.print(f"[bold cyan]Velan:[/bold cyan] {reply}")
    return reply, pending


async def run_text_loop(
    agent: VelanAgent,
    tts: Optional[PiperTTS],
    sqlite_store: SQLiteMemoryStore,
    thread_id: str,
) -> None:
    """Interactive text CLI loop sharing the exact same LangGraph & SQLite state."""
    console.print("[green]Text mode active.[/green] Commands: /facts, /history, /exit")
    await _speak(tts, None, "Velan online and ready in text mode.")

    while True:
        try:
            user_text = (await asyncio.to_thread(input, "\nYou> ")).strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_text:
            continue

        if user_text.lower() in {"/exit", "/quit", "exit", "quit"}:
            await _speak(tts, None, "Goodbye.")
            break
        if user_text.lower() == "/facts":
            facts = await sqlite_store.search_facts("", limit=20)
            if not facts:
                console.print("[dim]No long-term facts stored yet.[/dim]")
            else:
                for f in facts:
                    console.print(f"- [bold]{f['key']}[/bold]: {f['value']} ({f['category']})")
            continue
        if user_text.lower() == "/history":
            turns = await sqlite_store.get_recent_turns(thread_id, limit=12)
            for t in turns:
                console.print(f"[dim]{t['created_at']}[/dim] [bold]{t['role']}:[/bold] {t['content']}")
            continue

        reply, pending = await _handle_streaming_turn(agent, tts, None, user_text, thread_id)
        while pending is not None:
            await _speak(tts, None, reply)
            ans = (await asyncio.to_thread(input, "Confirm [y/N]> ")).strip()
            reply, pending = await agent.resume_confirmation(_is_affirmative(ans), thread_id=thread_id)
            if pending is None:
                await _speak(tts, None, reply)


async def run_voice_loop(
    settings: VelanSettings,
    agent: VelanAgent,
    stt: WhisperSTT,
    tts: Optional[PiperTTS],
    listener: VoiceListener,
    thread_id: str,
    verifier: Optional[SpeakerVerifier] = None,
) -> None:
    """Continuous hands-free voice loop with speaker verification, wake word, and streaming TTS."""
    await listener.start()
    wake_hint = (
        f"Say '{settings.wake_word}' to talk."
        if settings.wake_word_enabled
        else "Continuous listening enabled (no wake word required)."
    )
    console.print(f"[green]Voice mode active.[/green] {wake_hint} Press Ctrl+C to exit.")
    await _speak(tts, listener, "Velan online. Ready when you are.")

    follow_up_until = 0.0

    try:
        while True:
            now = time.monotonic()
            in_follow_up = now < follow_up_until
            status_label = "follow-up" if in_follow_up else "listening"
            console.print(f"[dim][{status_label}][/dim]", end="\r")

            wav_bytes = await listener.listen_utterance(timeout=1.0)
            if wav_bytes is None:
                continue

            if verifier is not None and verifier.is_enrolled:
                is_owner, sim = await verifier.verify_wav_bytes_async(wav_bytes)
                if not is_owner:
                    console.print(f"[dim]Ignored non-owner voice (sim={sim:.2f})[/dim]")
                    continue

            console.print("[yellow][transcribing][/yellow]   ", end="\r")
            try:
                transcript = await stt.transcribe_wav_bytes(wav_bytes)
            except Exception as exc:
                logging.exception("STT error: %s", exc)
                continue

            if not transcript:
                continue

            command_text = transcript
            if settings.wake_word_enabled and not in_follow_up:
                triggered, remainder = extract_wake_command(transcript, settings.wake_word)
                if not triggered:
                    console.print(f"[dim]Heard (ignored): {transcript}[/dim]")
                    continue
                if not remainder:
                    await _speak(tts, listener, "Yes?")
                    follow_up_until = time.monotonic() + settings.follow_up_window_s
                    continue
                command_text = remainder

            console.print(f"\n[bold green]You:[/bold green] {command_text}")
            if _is_exit_command(command_text):
                await _speak(tts, listener, "Shutting down. Goodbye.")
                break

            console.print("[magenta][thinking][/magenta]")
            reply, pending = await _handle_streaming_turn(agent, tts, listener, command_text, thread_id)

            while pending is not None:
                await _speak(tts, listener, reply)
                console.print("[bold yellow][awaiting owner voice confirmation: say yes or no][/bold yellow]")
                confirm_deadline = time.monotonic() + 12.0
                confirm_wav: Optional[bytes] = None
                while time.monotonic() < confirm_deadline:
                    remaining = max(0.5, confirm_deadline - time.monotonic())
                    candidate_wav = await listener.listen_utterance(timeout=remaining)
                    if candidate_wav is None:
                        break
                    if verifier is not None and verifier.is_enrolled:
                        is_owner, sim = await verifier.verify_wav_bytes_async(candidate_wav)
                        if not is_owner:
                            console.print(f"[dim]Ignored non-owner confirmation (sim={sim:.2f})[/dim]")
                            continue
                    confirm_wav = candidate_wav
                    break

                if confirm_wav is None:
                    reply, pending = await agent.resume_confirmation(False, thread_id=thread_id)
                else:
                    confirm_text = await stt.transcribe_wav_bytes(confirm_wav)
                    console.print(f"[bold green]You (confirm):[/bold green] {confirm_text or '(no speech)'}")
                    approved = _is_affirmative(confirm_text)
                    reply, pending = await agent.resume_confirmation(approved, thread_id=thread_id)

                if pending is None:
                    await _speak(tts, listener, reply)

            follow_up_until = time.monotonic() + settings.follow_up_window_s
    finally:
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
            f"LLM: {settings.ollama_model} | STT: {settings.whisper_model_path.name} ({settings.whisper_mode}) | "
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
        stt_kind = "whisper-server warm" if stt._server_ready else "whisper-cli"
        console.print(f"[green]✓[/green] STT ready ({settings.whisper_model_path.name}, {stt_kind})")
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
            await run_text_loop(agent, tts, sqlite_store, thread_id)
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
    parser.add_argument("--mode", choices=["voice", "text"], default="voice", help="Interaction mode")
    parser.add_argument("--no-wake-word", action="store_true", help="Listen continuously without wake word")
    parser.add_argument("--no-speaker-verify", action="store_true", help="Disable owner-only speaker verification")
    parser.add_argument("--enroll-voice", action="store_true", help="Record enrollment samples and build voiceprint")
    parser.add_argument("--no-tts", action="store_true", help="Disable Piper voice output")
    parser.add_argument("--thread", default="velan-main", help="SQLite conversation thread ID")
    parser.add_argument("--new-session", action="store_true", help="Start a fresh conversation thread ID")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    try:
        code = asyncio.run(async_main(args))
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user. Exiting.[/yellow]")
        code = 0
    sys.exit(code)


if __name__ == "__main__":
    main()
