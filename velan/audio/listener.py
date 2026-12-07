"""Continuous microphone capture with adaptive energy VAD and wake-word parsing."""

from __future__ import annotations

import asyncio
import re
from collections import deque
from typing import Optional

import numpy as np
import sherpa_onnx
import sounddevice as sd

from velan.audio.wav_utils import (
    encode_wav_bytes,
    float32_to_pcm16,
    resample_float32,
    to_mono_float32,
)
from velan.config import VelanSettings


_VELAN_PHONETIC_VARIANTS = (
    "velan",
    "vellan",
    "velen",
    "valen",
    "valan",
    "veelan",
    "velon",
    "velone",
    "velam",
    "veland",
    "velin",
    "verlan",
    "vilan",
    "villain",
    "phelan",
    "felan",
    "fellan",
    "waylon",
    "wailon",
    "wellan",
    "wellon",
    "whelan",
    "welen",
    "vaman",
    "veylan",
    "bellen",
    "balan",
)


def extract_wake_command(transcript: str, wake_word: str = "velan") -> tuple[bool, str]:
    """Check if transcript invokes the wake word and return (triggered, remainder).

    Accepts variations like 'Velan, open Chrome', 'Hey Velan what time is it',
    or just 'Velan' (including common whisper-tiny phonetic spellings).
    """
    text = transcript.strip()
    if not text:
        return False, ""

    ww_clean = wake_word.strip().lower()
    if ww_clean == "velan":
        ww_pattern = "(?:" + "|".join(re.escape(v) for v in _VELAN_PHONETIC_VARIANTS) + ")"
    else:
        ww_pattern = re.escape(ww_clean)

    pattern = rf"^\s*(?:hey|ok|okay|hi|yo)?[\s,]*\b{ww_pattern}\b[\s,:;.\-!?]*(.*)$"
    match = re.match(pattern, text, flags=re.IGNORECASE)
    if match:
        remainder = match.group(1).strip()
        return True, remainder

    inline_pattern = rf"\b(?:hey|okay|ok)?\s*{ww_pattern}\b[\s,:;.\-!?]+(.+)$"
    inline_match = re.search(inline_pattern, text, flags=re.IGNORECASE)
    if inline_match:
        return True, inline_match.group(1).strip()

    return False, text


class VoiceListener:
    """Async continuous microphone listener using neural Silero VAD (with RMS VAD fallback)."""

    def __init__(self, settings: VelanSettings) -> None:
        self.settings = settings
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._queue: Optional[asyncio.Queue[np.ndarray]] = None
        self._stream: Optional[sd.InputStream] = None
        self._paused = False
        self._actual_rate = settings.sample_rate
        self._noise_floor = settings.vad_min_rms * 0.6
        self._silero_vad: Optional[sherpa_onnx.VoiceActivityDetector] = self._build_silero_vad()
        self._silero_pending = np.empty(0, dtype=np.float32)
        self._silero_pre_buffer: deque[np.ndarray] = deque(
            maxlen=max(4, int(round(settings.vad_pre_buffer_s / (512.0 / 16000.0))))
        )
        self._silero_speech_chunks: list[np.ndarray] = []
        self._silero_in_speech = False

    def _build_silero_vad(self) -> Optional[sherpa_onnx.VoiceActivityDetector]:
        vad_path = getattr(self.settings, "vad_model_path", None)
        if vad_path is None or not vad_path.exists():
            return None
        try:
            cfg = sherpa_onnx.VadModelConfig(
                silero_vad=sherpa_onnx.SileroVadModelConfig(
                    model=str(vad_path),
                    threshold=float(getattr(self.settings, "silero_vad_threshold", 0.42)),
                    min_silence_duration=float(self.settings.vad_silence_duration_s),
                    min_speech_duration=float(self.settings.vad_min_speech_s),
                    window_size=512,
                    max_speech_duration=float(self.settings.vad_max_speech_s),
                ),
                sample_rate=16000,
                num_threads=1,
                debug=False,
            )
            return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30.0)
        except Exception:
            return None

    @property
    def is_running(self) -> bool:
        return self._stream is not None and self._stream.active

    def set_paused(self, paused: bool) -> None:
        """Pause or resume capturing audio frames (used while TTS is speaking)."""
        self._paused = paused
        if paused:
            if self._silero_vad is not None:
                self._silero_vad.reset()
            self._silero_pending = np.empty(0, dtype=np.float32)
            self._silero_pre_buffer.clear()
            self._silero_speech_chunks.clear()
            self._silero_in_speech = False
            if self._queue is not None:
                while not self._queue.empty():
                    try:
                        self._queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break

    def _open_stream(self) -> sd.InputStream:
        device = self.settings.input_device
        dev_info = sd.query_devices(device, kind="input")
        default_rate = int(dev_info.get("default_samplerate", self.settings.sample_rate))
        max_ch = int(dev_info.get("max_input_channels", 1))

        candidates = [
            (self.settings.sample_rate, 1),
            (self.settings.sample_rate, min(2, max_ch)),
            (default_rate, 1),
            (default_rate, min(2, max_ch)),
        ]

        last_err: Exception | None = None
        for rate, channels in candidates:
            if channels < 1:
                continue
            blocksize = max(1, int(rate * self.settings.block_duration_ms / 1000))
            try:
                stream = sd.InputStream(
                    samplerate=rate,
                    channels=channels,
                    dtype="float32",
                    blocksize=blocksize,
                    device=device,
                    callback=self._audio_callback,
                )
                stream.start()
                self._actual_rate = rate
                return stream
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Unable to open microphone input stream: {last_err}")

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,  # noqa: ARG002
        time_info: object,  # noqa: ARG002
        status: sd.CallbackFlags,  # noqa: ARG002
    ) -> None:
        if self._paused or self._loop is None or self._queue is None:
            return
        chunk = indata.copy()

        def _push() -> None:
            if self._queue is None:
                return
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            self._queue.put_nowait(chunk)

        self._loop.call_soon_threadsafe(_push)

    async def start(self) -> None:
        """Start the background sounddevice input stream."""
        if self._stream is not None:
            return
        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue(maxsize=400)
        self._stream = self._open_stream()

    async def stop(self) -> None:
        """Stop and close the input stream cleanly."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        self._queue = None

    async def listen_utterance(self, timeout: float | None = None) -> bytes | None:
        """Wait for a spoken utterance and return 16kHz mono WAV bytes, or None on timeout."""
        if self._stream is None:
            await self.start()
        assert self._queue is not None

        if self._silero_vad is not None:
            return await self._listen_utterance_silero(timeout=timeout)
        return await self._listen_utterance_rms(timeout=timeout)

    async def _listen_utterance_silero(self, timeout: float | None = None) -> bytes | None:
        """Detect speech segments via Silero VAD while keeping a rolling pre-buffer so onset syllables are never clipped."""
        assert self._queue is not None
        assert self._silero_vad is not None
        vad = self._silero_vad
        while not vad.empty():
            vad.pop()

        loop = asyncio.get_running_loop()
        deadline = (loop.time() + timeout) if timeout is not None else None
        window = 512  # 32ms @ 16kHz
        max_chunks = max(10, int(round(self.settings.vad_max_speech_s / (window / 16000.0))))

        while True:
            if self._paused:
                vad.reset()
                self._silero_pending = np.empty(0, dtype=np.float32)
                self._silero_pre_buffer.clear()
                self._silero_speech_chunks.clear()
                self._silero_in_speech = False
                await asyncio.sleep(0.05)
                if deadline is not None and loop.time() >= deadline:
                    return None
                continue

            wait_timeout = None
            if deadline is not None:
                remaining = deadline - loop.time()
                if remaining <= 0 and not self._silero_in_speech:
                    return None
                wait_timeout = max(0.05, remaining) if not self._silero_in_speech else 0.5

            try:
                raw = await asyncio.wait_for(self._queue.get(), timeout=wait_timeout)
            except asyncio.TimeoutError:
                if not self._silero_in_speech:
                    return None
                continue

            mono = to_mono_float32(raw)
            if self._actual_rate != 16000:
                mono = resample_float32(mono, self._actual_rate, 16000)

            self._silero_pending = (
                np.concatenate([self._silero_pending, mono]) if self._silero_pending.size else mono
            )
            while len(self._silero_pending) >= window:
                chunk = self._silero_pending[:window]
                self._silero_pending = self._silero_pending[window:]
                vad.accept_waveform(chunk.tolist())
                detected = vad.is_speech_detected()

                if not self._silero_in_speech:
                    self._silero_pre_buffer.append(chunk)
                    if detected or not vad.empty():
                        self._silero_in_speech = True
                        self._silero_speech_chunks = list(self._silero_pre_buffer)
                        self._silero_pre_buffer.clear()
                        if not vad.empty() and not detected:
                            while not vad.empty():
                                vad.pop()
                            combined = np.concatenate(self._silero_speech_chunks)
                            self._silero_speech_chunks.clear()
                            self._silero_in_speech = False
                            pcm16 = float32_to_pcm16(combined)
                            return encode_wav_bytes(pcm16, sample_rate=16000, channels=1)
                else:
                    self._silero_speech_chunks.append(chunk)
                    if not detected or not vad.empty() or len(self._silero_speech_chunks) >= max_chunks:
                        while not vad.empty():
                            vad.pop()
                        combined = np.concatenate(self._silero_speech_chunks)
                        self._silero_speech_chunks.clear()
                        self._silero_in_speech = False
                        pcm16 = float32_to_pcm16(combined)
                        return encode_wav_bytes(pcm16, sample_rate=16000, channels=1)

    async def _listen_utterance_rms(self, timeout: float | None = None) -> bytes | None:
        """Fallback energy-based adaptive RMS VAD."""
        assert self._queue is not None
        block_s = self.settings.block_duration_ms / 1000.0
        pre_blocks = max(1, int(round(self.settings.vad_pre_buffer_s / block_s)))
        silence_blocks_limit = max(1, int(round(self.settings.vad_silence_duration_s / block_s)))
        min_speech_blocks = max(1, int(round(self.settings.vad_min_speech_s / block_s)))
        max_speech_blocks = max(min_speech_blocks + 1, int(round(self.settings.vad_max_speech_s / block_s)))

        pre_buffer: deque[np.ndarray] = deque(maxlen=pre_blocks)
        speech_chunks: list[np.ndarray] = []
        in_speech = False
        silence_blocks = 0
        speech_blocks = 0
        voiced_blocks = 0

        loop = asyncio.get_running_loop()
        deadline = (loop.time() + timeout) if timeout is not None else None

        while True:
            if self._paused:
                pre_buffer.clear()
                speech_chunks.clear()
                in_speech = False
                silence_blocks = 0
                speech_blocks = 0
                voiced_blocks = 0
                await asyncio.sleep(0.05)
                if deadline is not None and loop.time() >= deadline:
                    return None
                continue

            wait_timeout = None
            if deadline is not None:
                remaining = deadline - loop.time()
                if remaining <= 0 and not in_speech:
                    return None
                wait_timeout = max(0.05, remaining) if not in_speech else 0.5

            try:
                raw = await asyncio.wait_for(self._queue.get(), timeout=wait_timeout)
            except asyncio.TimeoutError:
                if not in_speech:
                    return None
                continue

            mono = to_mono_float32(raw)
            if self._actual_rate != self.settings.sample_rate:
                mono = resample_float32(mono, self._actual_rate, self.settings.sample_rate)

            rms = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
            threshold = max(
                self.settings.vad_min_rms,
                self._noise_floor * self.settings.vad_energy_multiplier,
            )

            if not in_speech:
                # Slowly adapt ambient noise floor while idle
                self._noise_floor = 0.96 * self._noise_floor + 0.04 * min(rms, threshold)
                pre_buffer.append(mono)
                if rms >= threshold:
                    in_speech = True
                    speech_chunks.extend(pre_buffer)
                    pre_buffer.clear()
                    speech_blocks = 1
                    voiced_blocks = 1
                    silence_blocks = 0
            else:
                speech_chunks.append(mono)
                speech_blocks += 1
                if rms >= threshold * 0.75:
                    silence_blocks = 0
                    voiced_blocks += 1
                else:
                    silence_blocks += 1

                if silence_blocks >= silence_blocks_limit or speech_blocks >= max_speech_blocks:
                    if voiced_blocks >= min_speech_blocks:
                        combined = np.concatenate(speech_chunks)
                        pcm16 = float32_to_pcm16(combined)
                        return encode_wav_bytes(pcm16, sample_rate=self.settings.sample_rate, channels=1)
                    # Too short (likely a cough/click/transient); reset and keep listening
                    speech_chunks.clear()
                    in_speech = False
                    silence_blocks = 0
                    speech_blocks = 0
                    voiced_blocks = 0
