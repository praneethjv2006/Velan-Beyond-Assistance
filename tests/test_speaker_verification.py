"""Tests for CAM++ speaker verification, enrollment, and owner-only voice gating."""

import asyncio
from pathlib import Path

from velan.config import get_settings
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
    assert centroid.ndim == 1 and centroid.shape[0] == 512
    assert all(s >= 0.80 for s in loo_scores), f"Unexpected low self-similarity: {loo_scores}"

    # Verify owner's samples pass
    for w in wavs:
        ok, sim = verifier.verify_wav_bytes(w.read_bytes())
        assert ok is True, f"Owner sample {w.name} rejected with sim={sim:.3f}"
        assert sim >= test_settings.speaker_similarity_threshold

    # Verify non-owner voices are rejected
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
