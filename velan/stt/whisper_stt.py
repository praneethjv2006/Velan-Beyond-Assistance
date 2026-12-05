"""Async whisper.cpp STT engine with persistent whisper-server and fast greedy CLI fallback."""

from __future__ import annotations

import asyncio
import logging
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import httpx

from velan.config import VelanSettings

logger = logging.getLogger(__name__)

_NOISE_PATTERNS = re.compile(
    r"(\[BLANK_AUDIO\]|\[MUSIC\]|\[APPLAUSE\]|\[LAUGHTER\]|\(music\)|\(silence\)|\(wind[^)]*\)|\[inaudible\])",
    flags=re.IGNORECASE,
)


def clean_whisper_transcript(raw_text: str) -> str:
    """Strip whisper.cpp non-speech markers and normalize whitespace."""
    cleaned = _NOISE_PATTERNS.sub(" ", raw_text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned in {".", ",", "!", "?", "-", "..."}:
        return ""
    return cleaned


class WhisperSTT:
    """Asynchronous speech-to-text engine backed by whisper.cpp (server + CLI fallback)."""

    def __init__(self, settings: VelanSettings) -> None:
        self.settings = settings
        self._cli_path = settings.whisper_cli_path
        self._server_path = settings.whisper_server_path
        self._model_path = settings.whisper_model_path
        if not self._model_path.exists():
            raise FileNotFoundError(f"Whisper model not found at {self._model_path}")
        if not self._cli_path.exists() and not self._server_path.exists():
            raise FileNotFoundError(f"Neither whisper-cli.exe nor whisper-server.exe found.")

        self._server_proc: Optional[asyncio.subprocess.Process] = None
        self._http_client: Optional[httpx.AsyncClient] = None
        self._server_ready = False

    @property
    def server_url(self) -> str:
        return f"http://{self.settings.whisper_server_host}:{self.settings.whisper_server_port}"

    async def start(self) -> None:
        """Start persistent whisper-server if configured and available."""
        if self.settings.whisper_mode != "server" or not self._server_path.exists():
            return
        if self._server_ready and self._server_proc is not None and self._server_proc.returncode is None:
            return

        cmd = [
            str(self._server_path),
            "-m",
            str(self._model_path),
            "-t",
            str(self.settings.whisper_threads),
            "-bo",
            str(self.settings.whisper_best_of),
            "-bs",
            str(self.settings.whisper_beam_size),
            "-ac",
            str(self.settings.whisper_audio_ctx),
            "-l",
            self.settings.whisper_language,
            "--prompt",
            self.settings.whisper_initial_prompt,
            "-nf",
            "-nt",
            "--host",
            self.settings.whisper_server_host,
            "--port",
            str(self.settings.whisper_server_port),
        ]

        try:
            self._server_proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._http_client = httpx.AsyncClient(base_url=self.server_url, timeout=15.0)
            for _ in range(40):
                if self._server_proc.returncode is not None:
                    break
                try:
                    resp = await self._http_client.get("/", timeout=0.4)
                    if resp.status_code < 500:
                        self._server_ready = True
                        return
                except Exception:
                    await asyncio.sleep(0.05)
        except Exception as exc:
            logger.warning("whisper-server failed to start, falling back to whisper-cli: %s", exc)

        await self.stop()

    async def stop(self) -> None:
        """Terminate whisper-server and close HTTP pool cleanly."""
        self._server_ready = False
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
        if self._server_proc is not None:
            if self._server_proc.returncode is None:
                self._server_proc.terminate()
                try:
                    await asyncio.wait_for(self._server_proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    self._server_proc.kill()
            self._server_proc = None

    async def _transcribe_via_server(self, wav_bytes: bytes) -> Optional[str]:
        if not self._server_ready or self._http_client is None:
            return None
        try:
            resp = await self._http_client.post(
                "/inference",
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                data={"response_format": "json"},
            )
            resp.raise_for_status()
            payload = resp.json()
            return clean_whisper_transcript(str(payload.get("text", "")))
        except Exception as exc:
            logger.warning("whisper-server inference failed, falling back to CLI: %s", exc)
            return None

    async def transcribe_wav_file(self, wav_path: Path) -> str:
        """Transcribe an existing WAV file via server (if running) or greedy whisper-cli."""
        if not wav_path.exists():
            raise FileNotFoundError(f"Audio file not found: {wav_path}")

        if self._server_ready:
            wav_bytes = await asyncio.to_thread(wav_path.read_bytes)
            text = await self._transcribe_via_server(wav_bytes)
            if text is not None:
                return text

        # Use fast -ac 512 for <=10s clips (~320 KB PCM16 16kHz), fall back to full -ac 0 on longer audio.
        file_bytes = wav_path.stat().st_size
        audio_ctx = self.settings.whisper_audio_ctx if file_bytes <= 330_000 else 0

        cmd = [
            str(self._cli_path),
            "-m",
            str(self._model_path),
            "-f",
            str(wav_path),
            "-t",
            str(self.settings.whisper_threads),
            "-bo",
            str(self.settings.whisper_best_of),
            "-bs",
            str(self.settings.whisper_beam_size),
            "-ac",
            str(audio_ctx),
            "-l",
            self.settings.whisper_language,
            "--prompt",
            self.settings.whisper_initial_prompt,
            "-nt",
            "-np",
            "--no-fallback",
        ]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            err_msg = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"whisper-cli exited with {proc.returncode}: {err_msg}")

        return clean_whisper_transcript(stdout.decode("utf-8", errors="replace"))

    async def transcribe_wav_bytes(self, wav_bytes: bytes) -> str:
        """Transcribe in-memory WAV bytes directly over HTTP or via temp-file CLI fallback."""
        if self._server_ready:
            text = await self._transcribe_via_server(wav_bytes)
            if text is not None:
                return text

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_path = Path(tmp.name)
        try:
            tmp.write(wav_bytes)
            tmp.close()
            return await self.transcribe_wav_file(tmp_path)
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
