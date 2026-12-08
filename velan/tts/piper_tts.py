"""Async Piper TTS engine with chunk-level streaming and sentence-pipelined playback."""

from __future__ import annotations

import asyncio
from collections import deque
import io
import re
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import sounddevice as sd

from velan.config import VelanSettings


def _import_piper_classes() -> tuple[Any, Any]:
    """Import PiperVoice and SynthesisConfig safely even if D:\\Velan\\piper shadows 'piper'."""
    project_root_str = str(Path(__file__).resolve().parent.parent.parent).lower()

    def _is_shadowed(mod: Any) -> bool:
        mod_file = getattr(mod, "__file__", None)
        if mod_file is None:
            return True
        return Path(mod_file).resolve().parent.parent == Path(project_root_str)

    existing = sys.modules.get("piper")
    if existing is not None and _is_shadowed(existing):
        del sys.modules["piper"]

    original_sys_path = list(sys.path)
    try:
        sys.path = [
            p
            for p in original_sys_path
            if p not in ("", ".") and str(Path(p).resolve()).lower() != project_root_str
        ]
        from piper.config import SynthesisConfig
        from piper.voice import PiperVoice

        return PiperVoice, SynthesisConfig
    finally:
        sys.path = original_sys_path


def clean_text_for_speech(text: str) -> str:
    """Normalize markdown/URLs so Piper reads responses naturally."""
    cleaned = text.strip()
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://(?:www\.)?([^/\s]+)[^\s]*", r"\1", cleaned)
    cleaned = re.sub(r"```[\s\S]*?```", " ", cleaned)
    cleaned = cleaned.replace("`", "").replace("*", "").replace("#", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class PiperTTS:
    """In-process Piper TTS synthesizer with low-latency streaming playback."""

    def __init__(self, settings: VelanSettings) -> None:
        self.settings = settings
        if not settings.piper_model_path.exists():
            raise FileNotFoundError(f"Piper voice model not found: {settings.piper_model_path}")
        if not settings.piper_config_path.exists():
            raise FileNotFoundError(f"Piper voice config not found: {settings.piper_config_path}")

        PiperVoice, SynthesisConfig = _import_piper_classes()
        self._voice = PiperVoice.load(
            model_path=settings.piper_model_path,
            config_path=settings.piper_config_path,
            use_cuda=False,
        )
        self._syn_config = SynthesisConfig(
            length_scale=settings.piper_length_scale,
            volume=settings.piper_volume,
        )
        self._sample_rate: int = int(getattr(self._voice.config, "sample_rate", 22050))
        self._stop_event = threading.Event()
        self._flush_event = threading.Event()
        self._queue_resume_event = threading.Event()
        self._queue_resume_event.set()
        self._is_speaking = False
        self._recent_spoken: deque[str] = deque(maxlen=6)
        self._last_spoken_at: float = 0.0
        self._speak_lock = asyncio.Lock()

    @property
    def is_speaking(self) -> bool:
        """Return True while audio output stream is actively playing."""
        return self._is_speaking

    def _record_spoken(self, text: str) -> None:
        cleaned = re.sub(r"[^\w\s']", " ", text.lower())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned:
            self._recent_spoken.append(cleaned)
        self._last_spoken_at = time.monotonic()

    def is_likely_echo(self, transcript: str, window_s: float = 1.8) -> bool:
        """Return True if transcript closely matches words recently spoken by Piper TTS."""
        if not self._is_speaking and (time.monotonic() - self._last_spoken_at) > window_s:
            return False
        words = re.findall(r"[a-z0-9']+", transcript.lower())
        if len(words) < 2 or not self._recent_spoken:
            return False
        recent_joined = " ".join(self._recent_spoken)
        recent_words = set(recent_joined.split())
        overlap = sum(1 for w in words if w in recent_words)
        return (overlap / len(words)) >= 0.75

    def pause_queue(self) -> None:
        """Pause queued sentence playback (without blocking status announcements)."""
        self._queue_resume_event.clear()

    def resume_queue(self) -> None:
        """Resume queued sentence playback."""
        self._queue_resume_event.set()

    def interrupt_current_output(self) -> None:
        """Immediately cut off current TTS sentence playback and discard buffered audio."""
        self._flush_event.set()

    def stop_speaking(self) -> None:
        """Signal any active audio playback to stop immediately."""
        self._stop_event.set()
        self._flush_event.set()
        self._queue_resume_event.set()

    def _synthesize_pcm_sync(self, text: str) -> tuple[bytes, int, int]:
        spoken = clean_text_for_speech(text)
        if not spoken:
            return b"", self._sample_rate, 1

        pcm_parts: list[bytes] = []
        sample_rate = self._sample_rate
        channels = 1
        for chunk in self._voice.synthesize(spoken, syn_config=self._syn_config):
            sample_rate = chunk.sample_rate
            channels = chunk.sample_channels
            pcm_parts.append(chunk.audio_int16_bytes)
        return b"".join(pcm_parts), sample_rate, channels

    async def synthesize_to_wav_bytes(self, text: str) -> bytes:
        """Synthesize text to an in-memory WAV byte buffer."""
        pcm, sample_rate, channels = await asyncio.to_thread(self._synthesize_pcm_sync, text)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm)
        return buf.getvalue()

    def _write_pcm_to_stream(
        self,
        stream: sd.OutputStream,
        pcm: bytes,
        sample_rate: int,
        channels: int,
        respect_queue_pause: bool = False,
    ) -> None:
        if not pcm or self._stop_event.is_set():
            return
        if respect_queue_pause and not self._queue_resume_event.is_set():
            return
        audio = np.frombuffer(pcm, dtype="<i2")
        if channels > 1:
            audio = audio.reshape(-1, channels)

        chunk_frames = max(512, sample_rate // 15)  # ~66ms slices for responsive stop()
        for idx in range(0, len(audio), chunk_frames):
            if self._stop_event.is_set() or self._flush_event.is_set():
                break
            if respect_queue_pause and not self._queue_resume_event.is_set():
                break
            stream.write(np.ascontiguousarray(audio[idx : idx + chunk_frames]))

    def _stream_synthesize_and_play_sync(self, text: str) -> None:
        """Play each Piper AudioChunk immediately as soon as it is synthesized."""
        spoken = clean_text_for_speech(text)
        if not spoken:
            return

        stream: Optional[sd.OutputStream] = None
        try:
            for chunk in self._voice.synthesize(spoken, syn_config=self._syn_config):
                if self._stop_event.is_set():
                    break
                if stream is None:
                    stream = sd.OutputStream(
                        samplerate=chunk.sample_rate,
                        channels=chunk.sample_channels,
                        dtype="int16",
                        device=self.settings.output_device,
                    )
                    stream.start()
                self._write_pcm_to_stream(
                    stream,
                    chunk.audio_int16_bytes,
                    chunk.sample_rate,
                    chunk.sample_channels,
                )
        finally:
            if stream is not None:
                stream.stop()
                stream.close()

    async def speak(
        self,
        text: str,
        on_start: Optional[Callable[[], None]] = None,
        on_end: Optional[Callable[[], None]] = None,
    ) -> None:
        """Synthesize and stream playback chunk-by-chunk without waiting for full synthesis."""
        spoken = clean_text_for_speech(text)
        if not spoken:
            return

        async with self._speak_lock:
            self._stop_event.clear()
            self._flush_event.clear()
            self._record_spoken(spoken)
            self._is_speaking = True
            if on_start is not None:
                on_start()
            try:
                await asyncio.to_thread(self._stream_synthesize_and_play_sync, spoken)
            finally:
                self._is_speaking = False
                self._last_spoken_at = time.monotonic()
                if on_end is not None:
                    on_end()

    async def speak_sentence_queue(
        self,
        sentence_queue: asyncio.Queue[Optional[str]],
        on_start: Optional[Callable[[], None]] = None,
        on_end: Optional[Callable[[], None]] = None,
    ) -> None:
        """Consume streamed sentences from an asyncio.Queue and play continuously with pre-synthesis."""
        self._stop_event.clear()
        self._flush_event.clear()
        self._queue_resume_event.set()
        started = False
        stream: Optional[sd.OutputStream] = None
        synth_task: Optional[asyncio.Task[tuple[bytes, int, int]]] = None
        current_cleaned = ""

        async def _close_stream_if_open() -> None:
            nonlocal stream, started
            if stream is not None:
                await asyncio.to_thread(stream.stop)
                await asyncio.to_thread(stream.close)
                stream = None
            self._is_speaking = False
            self._last_spoken_at = time.monotonic()
            if started and on_end is not None:
                on_end()
            started = False

        async def _flush_pending_output() -> None:
            nonlocal synth_task
            if synth_task is not None and not synth_task.done():
                synth_task.cancel()
                try:
                    await synth_task
                except BaseException:
                    pass
            synth_task = None
            await _close_stream_if_open()
            seen_end = False
            while not sentence_queue.empty():
                try:
                    item = sentence_queue.get_nowait()
                    if item is None:
                        seen_end = True
                except asyncio.QueueEmpty:
                    break
            if seen_end:
                sentence_queue.put_nowait(None)
            self._flush_event.clear()

        try:
            while True:
                if self._flush_event.is_set():
                    await _flush_pending_output()
                while not self._queue_resume_event.is_set() and not self._stop_event.is_set():
                    if self._flush_event.is_set():
                        await _flush_pending_output()
                        break
                    await asyncio.sleep(0.05)
                if self._stop_event.is_set():
                    break

                if synth_task is None:
                    sentence = await sentence_queue.get()
                    if sentence is None or self._stop_event.is_set():
                        break
                    if self._flush_event.is_set():
                        await _flush_pending_output()
                        continue
                    cleaned = clean_text_for_speech(sentence)
                    if not cleaned:
                        continue
                    current_cleaned = cleaned
                    synth_task = asyncio.create_task(
                        asyncio.to_thread(self._synthesize_pcm_sync, cleaned)
                    )

                pcm, rate, channels = await synth_task
                synth_task = None
                if self._flush_event.is_set():
                    await _flush_pending_output()
                    continue

                # Peek next sentence immediately to overlap synthesis with playback!
                try:
                    next_sentence = sentence_queue.get_nowait()
                    if next_sentence is None:
                        # Put sentinel back so loop exits after playing current audio
                        sentence_queue.put_nowait(None)
                    else:
                        next_cleaned = clean_text_for_speech(next_sentence)
                        if next_cleaned:
                            synth_task = asyncio.create_task(
                                asyncio.to_thread(self._synthesize_pcm_sync, next_cleaned)
                            )
                except asyncio.QueueEmpty:
                    pass

                while not self._queue_resume_event.is_set() and not self._stop_event.is_set():
                    if self._flush_event.is_set():
                        break
                    await asyncio.sleep(0.05)

                if self._flush_event.is_set():
                    await _flush_pending_output()
                    continue

                if not pcm or self._stop_event.is_set():
                    continue

                async with self._speak_lock:
                    if self._stop_event.is_set():
                        break
                    if self._flush_event.is_set():
                        await _flush_pending_output()
                        continue
                    if not self._queue_resume_event.is_set():
                        await _close_stream_if_open()
                        continue

                    if not started:
                        started = True
                        if on_start is not None:
                            on_start()

                    self._is_speaking = True
                    if current_cleaned:
                        self._record_spoken(current_cleaned)

                    if stream is None:
                        stream = await asyncio.to_thread(
                            lambda: sd.OutputStream(
                                samplerate=rate,
                                channels=channels,
                                dtype="int16",
                                device=self.settings.output_device,
                            )
                        )
                        await asyncio.to_thread(stream.start)

                    await asyncio.to_thread(self._write_pcm_to_stream, stream, pcm, rate, channels, True)
                    self._last_spoken_at = time.monotonic()
                    if self._flush_event.is_set():
                        await _flush_pending_output()
                    elif not self._queue_resume_event.is_set():
                        await _close_stream_if_open()
        finally:
            if synth_task is not None and not synth_task.done():
                synth_task.cancel()
            await _close_stream_if_open()
