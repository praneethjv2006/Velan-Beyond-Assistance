"""Audio conversion and WAV encoding utilities."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Convert mono or multi-channel audio array to 1D float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[1] > 1:
            arr = arr.mean(axis=1)
        else:
            arr = arr[:, 0]
    return np.ascontiguousarray(arr, dtype=np.float32)


def resample_float32(audio: np.ndarray, src_rate: int, dst_rate: int = 16000) -> np.ndarray:
    """Resample 1D float32 audio using linear interpolation when rates differ."""
    mono = to_mono_float32(audio)
    if src_rate == dst_rate or mono.size == 0:
        return mono
    duration = mono.size / float(src_rate)
    dst_len = max(1, int(round(duration * dst_rate)))
    x_old = np.linspace(0.0, 1.0, num=mono.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, mono).astype(np.float32)


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    """Convert float32 audio in [-1.0, 1.0] to little-endian 16-bit PCM bytes."""
    clipped = np.clip(to_mono_float32(audio), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    return pcm.tobytes()


def encode_wav_bytes(pcm16: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wrap raw 16-bit PCM bytes in a WAV header."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


def write_wav_file(
    path: Path,
    pcm16: bytes,
    sample_rate: int = 16000,
    channels: int = 1,
) -> Path:
    """Write 16-bit PCM bytes to a WAV file on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return path
