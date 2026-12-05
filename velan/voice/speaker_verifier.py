"""Low-latency local speaker verification using 3D-Speaker CAM++ ONNX via sherpa-onnx."""

from __future__ import annotations

import asyncio
import io
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import sherpa_onnx

from velan.audio.wav_utils import resample_float32, to_mono_float32
from velan.config import VelanSettings


def decode_wav_bytes_to_16k_float32(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode in-memory WAV bytes to mono float32 at 16 kHz."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sample_width == 2:
        arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 4:
        arr = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    if channels > 1:
        arr = arr.reshape(-1, channels)
    mono = to_mono_float32(arr)
    if sample_rate != 16000:
        mono = resample_float32(mono, src_rate=sample_rate, dst_rate=16000)
    return mono, 16000


def load_wav_file_to_16k_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    """Load a WAV file from disk into 16 kHz mono float32."""
    return decode_wav_bytes_to_16k_float32(wav_path.read_bytes())


class SpeakerVerifier:
    """Extracts CAM++ speaker embeddings and verifies incoming audio against the owner's voiceprint."""

    def __init__(self, settings: VelanSettings) -> None:
        self.settings = settings
        if not settings.speaker_model_path.exists():
            raise FileNotFoundError(
                f"Speaker verification ONNX model not found at {settings.speaker_model_path}"
            )
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(settings.speaker_model_path),
            num_threads=settings.speaker_threads,
            debug=False,
        )
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self._voiceprint: Optional[np.ndarray] = None

    @property
    def is_enrolled(self) -> bool:
        return self._voiceprint is not None

    def extract_embedding(self, audio_16k: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Compute L2-normalized speaker embedding from 16 kHz mono float32 audio."""
        mono = to_mono_float32(audio_16k)
        if sample_rate != 16000:
            mono = resample_float32(mono, src_rate=sample_rate, dst_rate=16000)
            sample_rate = 16000

        stream = self._extractor.create_stream()
        stream.accept_waveform(sample_rate, mono.tolist())
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            raise ValueError("Audio utterance too short for speaker embedding extraction.")
        vec = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        return vec

    def extract_embedding_from_wav_bytes(self, wav_bytes: bytes) -> np.ndarray:
        """Extract normalized speaker embedding directly from in-memory WAV bytes."""
        audio, sr = decode_wav_bytes_to_16k_float32(wav_bytes)
        return self.extract_embedding(audio, sr)

    def enroll_from_wav_paths(
        self,
        wav_paths: list[Path],
        output_path: Optional[Path] = None,
    ) -> tuple[np.ndarray, list[float]]:
        """Compute centroid voiceprint from enrollment WAV files and return (voiceprint, loo_scores)."""
        if not wav_paths:
            raise ValueError("No WAV files provided for speaker enrollment.")

        embeddings: list[np.ndarray] = []
        for path in wav_paths:
            audio, sr = load_wav_file_to_16k_float32(path)
            embeddings.append(self.extract_embedding(audio, sr))

        centroid = np.mean(embeddings, axis=0).astype(np.float32)
        centroid /= float(np.linalg.norm(centroid)) + 1e-8

        loo_scores: list[float] = []
        if len(embeddings) >= 2:
            for idx in range(len(embeddings)):
                others = np.mean([embeddings[j] for j in range(len(embeddings)) if j != idx], axis=0)
                others /= float(np.linalg.norm(others)) + 1e-8
                loo_scores.append(float(np.dot(embeddings[idx], others)))
        else:
            loo_scores.append(1.0)

        self._voiceprint = centroid
        target_out = output_path or self.settings.speaker_voiceprint_path
        target_out.parent.mkdir(parents=True, exist_ok=True)
        np.save(target_out, centroid)
        return centroid, loo_scores

    def ensure_enrolled(self) -> bool:
        """Load saved voiceprint, or auto-build it from enrollment WAV recordings if present."""
        vp_path = self.settings.speaker_voiceprint_path
        if vp_path.exists():
            vec = np.load(vp_path).astype(np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                self._voiceprint = vec / norm
                return True

        enroll_dir = self.settings.speaker_enrollment_dir
        if enroll_dir.exists():
            wavs = sorted(enroll_dir.glob("*.wav"))
            if wavs:
                self.enroll_from_wav_paths(wavs, output_path=vp_path)
                return True
        return False

    def verify_wav_bytes(self, wav_bytes: bytes) -> tuple[bool, float]:
        """Verify whether WAV bytes match the enrolled owner's voiceprint."""
        if self._voiceprint is None:
            return True, 1.0
        try:
            emb = self.extract_embedding_from_wav_bytes(wav_bytes)
        except ValueError:
            return False, 0.0
        score = float(np.dot(emb, self._voiceprint))
        return score >= self.settings.speaker_similarity_threshold, score

    async def verify_wav_bytes_async(self, wav_bytes: bytes) -> tuple[bool, float]:
        """Non-blocking speaker verification for the async voice loop."""
        return await asyncio.to_thread(self.verify_wav_bytes, wav_bytes)
