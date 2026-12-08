"""Low-latency local speaker verification using 3D-Speaker CAM++ ONNX via sherpa-onnx."""

from __future__ import annotations

import asyncio
import io
import threading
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


def preprocess_speech_with_stats(
    audio_16k: np.ndarray,
    sample_rate: int = 16000,
) -> tuple[np.ndarray, float]:
    """Remove DC offset, trim leading/trailing VAD silence, normalize, and return (audio, active_speech_s).

    Uses the 85th-percentile frame RMS (rather than max peak) so a single loud plosive or click
    never masks normal spoken vowels.
    """
    mono = to_mono_float32(audio_16k)
    if sample_rate != 16000:
        mono = resample_float32(mono, src_rate=sample_rate, dst_rate=16000)
        sample_rate = 16000

    if mono.size == 0:
        return mono, 0.0

    mono = mono.astype(np.float32) - float(np.mean(mono))
    frame_len = max(1, int(0.02 * sample_rate))  # 20ms frames
    n_frames = len(mono) // frame_len
    active_speech_s = len(mono) / float(sample_rate)

    if n_frames > 0:
        frames = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(frames**2, axis=1))
        ref_rms = float(np.percentile(rms, 85))
        if ref_rms > 1e-5:
            noise_floor = float(np.percentile(rms, 20))
            thresh = max(ref_rms * 0.16, noise_floor * 2.0, 1e-4)
            active = np.where(rms >= thresh)[0]
            if len(active) > 0:
                active_speech_s = len(active) * 0.02
                pad_frames = 3  # 60ms margin on each side
                start_idx = max(0, int(active[0]) - pad_frames) * frame_len
                end_idx = min(len(mono), (int(active[-1]) + 1 + pad_frames) * frame_len)
                trimmed = mono[start_idx:end_idx]
                if len(trimmed) >= int(0.22 * sample_rate):
                    mono = trimmed
            else:
                active_speech_s = 0.0

    peak = float(np.max(np.abs(mono)))
    if peak > 1e-5:
        mono = mono / peak * 0.9
    return mono.astype(np.float32), active_speech_s


def preprocess_speech_for_speaker(audio_16k: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Preprocess speech audio by removing DC offset, trimming silence, and peak-normalizing."""
    processed, _ = preprocess_speech_with_stats(audio_16k, sample_rate=sample_rate)
    return processed


def _prototypes_path_for(voiceprint_path: Path) -> Path:
    return voiceprint_path.with_name(f"{voiceprint_path.stem}_prototypes.npy")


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
        self._vad_lock = threading.Lock()
        self._silero_vad: Optional[sherpa_onnx.VoiceActivityDetector] = self._build_silero_vad()
        self._voiceprint: Optional[np.ndarray] = None
        self._prototypes: Optional[np.ndarray] = None

    def _build_silero_vad(self) -> Optional[sherpa_onnx.VoiceActivityDetector]:
        vad_path = getattr(self.settings, "vad_model_path", None)
        if vad_path is None or not vad_path.exists():
            return None
        try:
            cfg = sherpa_onnx.VadModelConfig(
                silero_vad=sherpa_onnx.SileroVadModelConfig(
                    model=str(vad_path),
                    threshold=min(0.28, float(getattr(self.settings, "silero_vad_threshold", 0.30))),
                    min_silence_duration=0.15,
                    min_speech_duration=0.06,
                    window_size=512,
                    max_speech_duration=12.0,
                ),
                sample_rate=16000,
                num_threads=1,
                debug=False,
            )
            return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30.0)
        except Exception:
            return None

    def _preprocess_for_verification(
        self,
        audio_16k: np.ndarray,
        sample_rate: int = 16000,
    ) -> tuple[np.ndarray, float]:
        """Extract clean speech via Silero VAD (with RMS fallback for ultra-short words)."""
        mono = to_mono_float32(audio_16k)
        if sample_rate != 16000:
            mono = resample_float32(mono, src_rate=sample_rate, dst_rate=16000)
        if mono.size == 0:
            return mono, 0.0

        mono = mono.astype(np.float32) - float(np.mean(mono))
        if self._silero_vad is not None and len(mono) >= 512:
            with self._vad_lock:
                self._silero_vad.reset()
                for off in range(0, len(mono), 512):
                    chunk = mono[off : off + 512]
                    if len(chunk) < 512:
                        chunk = np.pad(chunk, (0, 512 - len(chunk)))
                    self._silero_vad.accept_waveform(chunk.tolist())
                self._silero_vad.flush()
                segments: list[np.ndarray] = []
                while not self._silero_vad.empty():
                    seg = np.asarray(self._silero_vad.front.samples, dtype=np.float32)
                    if seg.size > 0:
                        segments.append(seg)
                    self._silero_vad.pop()
            if segments:
                speech = np.concatenate(segments)
                active_s = len(speech) / 16000.0
                peak = float(np.max(np.abs(speech)))
                if peak > 1e-5:
                    speech = speech / peak * 0.9
                return speech.astype(np.float32), active_s
            # Fallback to RMS speech trimming if audible speech was missed by Silero on a crisp single word
            if float(np.sqrt(np.mean(mono**2))) >= 0.008:
                return preprocess_speech_with_stats(mono, sample_rate=16000)
            return mono, 0.0

        return preprocess_speech_with_stats(mono, sample_rate=16000)

    @property
    def is_enrolled(self) -> bool:
        return self._voiceprint is not None

    @property
    def embedding_dim(self) -> int:
        return int(self._extractor.dim)

    def effective_threshold(self, active_speech_s: float) -> float:
        """Adjust cosine similarity threshold for short single-word commands vs full sentences."""
        base = float(self.settings.speaker_similarity_threshold)
        if active_speech_s < 0.75:
            return max(0.24, base - 0.16)
        if active_speech_s < 1.40:
            return max(0.32, base - 0.08)
        return base

    def _compute_raw_embedding(self, processed_16k: np.ndarray) -> np.ndarray:
        stream = self._extractor.create_stream()
        stream.accept_waveform(16000, processed_16k.tolist())
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            raise ValueError("Audio utterance too short for speaker embedding extraction.")
        vec = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        return vec

    def extract_embedding(self, audio_16k: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Compute L2-normalized speaker embedding from preprocessed 16 kHz mono float32 audio."""
        processed, _ = self._preprocess_for_verification(audio_16k, sample_rate=sample_rate)
        return self._compute_raw_embedding(processed)

    def extract_embedding_from_wav_bytes(self, wav_bytes: bytes) -> np.ndarray:
        """Extract normalized speaker embedding directly from in-memory WAV bytes."""
        audio, sr = decode_wav_bytes_to_16k_float32(wav_bytes)
        return self.extract_embedding(audio, sr)

    def enroll_from_wav_paths(
        self,
        wav_paths: list[Path],
        output_path: Optional[Path] = None,
    ) -> tuple[np.ndarray, list[float]]:
        """Compute centroid + short-window prototypes from enrollment WAVs and save voiceprint."""
        if not wav_paths:
            raise ValueError("No WAV files provided for speaker enrollment.")

        full_embeddings: list[np.ndarray] = []
        processed_samples: list[np.ndarray] = []
        for path in wav_paths:
            audio, sr = load_wav_file_to_16k_float32(path)
            proc, active_s = self._preprocess_for_verification(audio, sample_rate=sr)
            if active_s < 0.18:
                proc, _ = preprocess_speech_with_stats(audio, sample_rate=sr)
            processed_samples.append(proc)
            full_embeddings.append(self._compute_raw_embedding(proc))

        centroid = np.mean(full_embeddings, axis=0).astype(np.float32)
        centroid /= float(np.linalg.norm(centroid)) + 1e-8

        loo_scores: list[float] = []
        if len(full_embeddings) >= 2:
            for idx in range(len(full_embeddings)):
                others = np.mean([full_embeddings[j] for j in range(len(full_embeddings)) if j != idx], axis=0)
                others /= float(np.linalg.norm(others)) + 1e-8
                loo_scores.append(float(np.dot(full_embeddings[idx], others)))
        else:
            loo_scores.append(1.0)

        # Build clean multi-scale prototypes (full samples + 0.6s/1.0s active windows) for short commands
        prototypes: list[np.ndarray] = list(full_embeddings)
        for proc in processed_samples:
            for dur_s in (0.6, 1.0):
                win_len = int(dur_s * 16000)
                if len(proc) < win_len:
                    continue
                for off in range(0, len(proc) - win_len + 1, int(0.4 * 16000)):
                    seg = proc[off : off + win_len]
                    if float(np.sqrt(np.mean(seg**2))) < 0.04:
                        continue
                    try:
                        sub_emb = self._compute_raw_embedding(seg)
                    except ValueError:
                        continue
                    if float(np.dot(sub_emb, centroid)) >= 0.45:
                        prototypes.append(sub_emb)

        proto_matrix = np.stack(prototypes).astype(np.float32)
        self._voiceprint = centroid
        self._prototypes = proto_matrix

        target_out = output_path or self.settings.speaker_voiceprint_path
        target_out.parent.mkdir(parents=True, exist_ok=True)
        np.save(target_out, centroid)
        np.save(_prototypes_path_for(target_out), proto_matrix)
        return centroid, loo_scores

    def ensure_enrolled(self) -> bool:
        """Load saved voiceprint + prototypes (matching current model dim), or rebuild from WAVs."""
        vp_path = self.settings.speaker_voiceprint_path
        proto_path = _prototypes_path_for(vp_path)
        if vp_path.exists():
            vec = np.load(vp_path).astype(np.float32)
            norm = float(np.linalg.norm(vec))
            if vec.ndim == 1 and vec.shape[0] == self.embedding_dim and norm > 0:
                self._voiceprint = vec / norm
                if proto_path.exists():
                    pmat = np.load(proto_path).astype(np.float32)
                    if pmat.ndim == 2 and pmat.shape[1] == self.embedding_dim and len(pmat) > 0:
                        self._prototypes = pmat
                        return True
                # If prototypes are missing and enrollment WAVs exist, enrich voiceprint once
                enroll_dir = self.settings.speaker_enrollment_dir
                if enroll_dir.exists() and sorted(enroll_dir.glob("*.wav")):
                    self.enroll_from_wav_paths(sorted(enroll_dir.glob("*.wav")), output_path=vp_path)
                return True

        enroll_dir = self.settings.speaker_enrollment_dir
        if enroll_dir.exists():
            wavs = sorted(enroll_dir.glob("*.wav"))
            if wavs:
                self.enroll_from_wav_paths(wavs, output_path=vp_path)
                return True
        return False

    def _score_embedding(self, emb: np.ndarray) -> float:
        assert self._voiceprint is not None
        centroid_sim = float(np.dot(emb, self._voiceprint))
        if self._prototypes is None or len(self._prototypes) == 0:
            return centroid_sim
        sims = self._prototypes @ emb
        k = min(3, len(sims))
        topk_sim = float(np.mean(np.sort(sims)[-k:]))
        hybrid = 0.5 * centroid_sim + 0.5 * topk_sim
        return max(centroid_sim, hybrid)

    def verify_wav_bytes(self, wav_bytes: bytes, barge_in: bool = False) -> tuple[bool, float]:
        """Verify whether WAV bytes match the enrolled owner's voiceprint."""
        if self._voiceprint is None:
            return True, 1.0
        try:
            audio, sr = decode_wav_bytes_to_16k_float32(wav_bytes)
            processed, active_speech_s = self._preprocess_for_verification(audio, sample_rate=sr)
            if active_speech_s < 0.18:
                return False, 0.0
            emb = self._compute_raw_embedding(processed)
        except ValueError:
            return False, 0.0

        score = self._score_embedding(emb)
        if score >= self.effective_threshold(active_speech_s):
            return True, score

        # During TTS playback, speaker bleed can precede the owner's short barge-in ("wait...").
        # Check overlapping 0.9s sub-windows (including the trailing tail) for the owner's voice.
        if barge_in and len(processed) >= int(0.85 * 16000):
            win = int(0.9 * 16000)
            step = int(0.45 * 16000)
            offsets = list(range(max(0, len(processed) - win), -1, -step))
            best_win_score = score
            win_thresh = self.effective_threshold(0.9)
            for off in offsets:
                seg = processed[off : off + win]
                if len(seg) < int(0.5 * 16000) or float(np.sqrt(np.mean(seg**2))) < 0.025:
                    continue
                try:
                    sub_emb = self._compute_raw_embedding(seg)
                except ValueError:
                    continue
                sub_score = self._score_embedding(sub_emb)
                if sub_score > best_win_score:
                    best_win_score = sub_score
                if sub_score >= win_thresh:
                    return True, sub_score
            return False, best_win_score

        return False, score

    async def verify_wav_bytes_async(self, wav_bytes: bytes, barge_in: bool = False) -> tuple[bool, float]:
        """Non-blocking speaker verification for the async voice loop."""
        return await asyncio.to_thread(self.verify_wav_bytes, wav_bytes, barge_in)
