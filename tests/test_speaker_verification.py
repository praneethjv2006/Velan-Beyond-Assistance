"""Tests for CAM++ speaker verification, enrollment, and owner-only voice gating."""

import asyncio
from pathlib import Path

from velan.config import VelanSettings, get_settings
from velan.voice.speaker_verifier import SpeakerVerifier


def test_speaker_enrollment_and_verification(tmp_path: Path) -> None:
    settings = get_settings()
    enroll_dir = settings.speaker_enrollment_dir
    wavs = sorted(enroll_dir.glob("*.wav"))
    assert len(wavs) == 5, "Expected 5 enrollment WAV samples in data/voice_enrollment"

    vp_out = tmp_path / "owner_voiceprint.npy"
    test_settings = settings.model_copy(update={"speaker_voiceprint_path": vp_out})
    verifier = SpeakerVerifier(test_settings)

    centroid, loo_scores = verifier.enroll_from_wav_paths(wavs, output_path=vp_out)
    assert vp_out.exists()
    assert centroid.ndim == 1 and centroid.shape[0] == verifier.embedding_dim
    assert all(s >= 0.80 for s in loo_scores), f"Unexpected low self-similarity: {loo_scores}"

    # Verify owner's samples pass
    for w in wavs:
        ok, sim = verifier.verify_wav_bytes(w.read_bytes())
        assert ok is True, f"Owner sample {w.name} rejected with sim={sim:.3f}"
        assert sim >= test_settings.speaker_similarity_threshold

    # Verify short VAD-padded owner utterances (e.g. 0.5s command + 0.85s silence) still pass
    import numpy as np
    from velan.audio.wav_utils import encode_wav_bytes, float32_to_pcm16
    from velan.voice.speaker_verifier import load_wav_file_to_16k_float32

    sample_audio, sr = load_wav_file_to_16k_float32(wavs[0])
    seg_len = int(0.6 * sr)
    best_off = max(
        range(0, len(sample_audio) - seg_len + 1, int(0.2 * sr)),
        key=lambda o: float(np.sqrt(np.mean(sample_audio[o : o + seg_len] ** 2))),
    )
    padded = np.concatenate(
        [
            np.zeros(int(0.30 * sr), dtype=np.float32),
            sample_audio[best_off : best_off + seg_len] * 0.2,
            np.zeros(int(0.55 * sr), dtype=np.float32),
        ]
    )
    padded_wav = encode_wav_bytes(float32_to_pcm16(padded), sample_rate=16000, channels=1)
    ok_short, sim_short = verifier.verify_wav_bytes(padded_wav)
    assert ok_short is True, f"Short padded owner utterance rejected (sim={sim_short:.3f})"

    # Verify non-owner voices are rejected (both full and short clips)
    for other_wav in (
        settings.project_root / "piper" / "test-bryce.wav",
        settings.project_root / "whisper.cpp" / "samples" / "jfk.wav",
    ):
        ok_other, sim_other = verifier.verify_wav_bytes(other_wav.read_bytes())
        assert ok_other is False, f"Other voice {other_wav.name} falsely accepted (sim={sim_other:.3f})"
        assert sim_other < test_settings.speaker_similarity_threshold


def test_speaker_verifier_async_and_auto_enroll(tmp_path: Path) -> None:
    settings = get_settings()
    vp_out = tmp_path / "auto_vp.npy"
    test_settings = settings.model_copy(update={"speaker_voiceprint_path": vp_out})

    verifier = SpeakerVerifier(test_settings)
    assert verifier.ensure_enrolled() is True
    assert vp_out.exists()

    sample_bytes = (settings.speaker_enrollment_dir / "sample_1.wav").read_bytes()
    ok, sim = asyncio.run(verifier.verify_wav_bytes_async(sample_bytes))
    assert ok is True
    assert sim >= 0.80


def test_voice_listener_ignores_single_click_transient(tmp_path: Path) -> None:
    import numpy as np
    from velan.audio.listener import VoiceListener

    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        vad_model_path=tmp_path / "missing_silero.onnx",
        vad_min_rms=0.012,
        vad_min_speech_s=0.25,
        vad_silence_duration_s=0.10,
    )
    listener = VoiceListener(settings)
    listener._queue = asyncio.Queue(maxsize=100)
    listener._actual_rate = 16000

    # Push a single 20ms click followed by pure silence -> must NOT return an utterance
    block_len = int(16000 * settings.block_duration_ms / 1000)
    listener._queue.put_nowait(np.ones(block_len, dtype=np.float32) * 0.25)
    for _ in range(15):
        listener._queue.put_nowait(np.zeros(block_len, dtype=np.float32))

    async def _run() -> bytes | None:
        # Mock _stream as non-None so listen_utterance reads from _queue directly
        listener._stream = object()  # type: ignore[assignment]
        return await listener.listen_utterance(timeout=0.35)

    assert asyncio.run(_run()) is None


def test_voice_listener_silero_vad_speech_and_noise(tmp_path: Path) -> None:
    import numpy as np
    from velan.audio.listener import VoiceListener
    from velan.voice.speaker_verifier import load_wav_file_to_16k_float32

    settings = get_settings().model_copy(
        update={
            "data_dir": tmp_path / "data",
            "logs_dir": tmp_path / "logs",
            "vad_silence_duration_s": 0.45,
        }
    )
    listener = VoiceListener(settings)
    assert listener._silero_vad is not None
    listener._queue = asyncio.Queue(maxsize=400)
    listener._actual_rate = 16000
    listener._stream = object()  # type: ignore[assignment]

    # 1. Pure noise + click must not trigger Silero VAD
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.015, 16000).astype(np.float32)
    noise[4000:4320] += 0.35
    for off in range(0, len(noise), 320):
        listener._queue.put_nowait(noise[off : off + 320])
    assert asyncio.run(listener.listen_utterance(timeout=0.15)) is None

    # 2. Real human speech sample must trigger and return WAV bytes
    speech, _ = load_wav_file_to_16k_float32(settings.speaker_enrollment_dir / "sample_4.wav")
    for off in range(0, len(speech), 320):
        listener._queue.put_nowait(speech[off : off + 320])
    for _ in range(30):
        listener._queue.put_nowait(np.zeros(320, dtype=np.float32))
    wav = asyncio.run(listener.listen_utterance(timeout=0.5))
    assert wav is not None and wav[:4] == b"RIFF"
