"""Tests for audio helpers, wake word parsing, whisper.cpp STT, and Piper TTS."""

import asyncio
import io
import wave

import numpy as np

from velan.audio.listener import extract_wake_command
from velan.audio.wav_utils import encode_wav_bytes, float32_to_pcm16, resample_float32, to_mono_float32
from velan.config import get_settings
from velan.stt.whisper_stt import WhisperSTT, clean_whisper_transcript
from velan.tts.piper_tts import PiperTTS, clean_text_for_speech


def test_wake_word_extraction() -> None:
    assert extract_wake_command("Velan, open notepad", "velan") == (True, "open notepad")
    assert extract_wake_command("Hey Velan what time is it?", "velan") == (True, "what time is it?")
    assert extract_wake_command("Hey villain, open notepad.", "velan") == (True, "open notepad.")
    assert extract_wake_command("Whelan, open youtube", "velan") == (True, "open youtube")
    assert extract_wake_command("Vellan check system information", "velan") == (
        True,
        "check system information",
    )
    assert extract_wake_command("Velan", "velan") == (True, "")
    assert extract_wake_command("Open notepad please", "velan") == (False, "Open notepad please")


def test_cleaners() -> None:
    assert clean_whisper_transcript(" [BLANK_AUDIO]  Hello world (music) ") == "Hello world"
    assert clean_whisper_transcript("(dah) (singing in foreign language)") == ""
    assert clean_whisper_transcript("[BLANK_AUDIO]") == ""
    assert clean_text_for_speech("Check [this](https://example.com/a/b) and `code` **now**.") == (
        "Check this and code now."
    )


def test_audio_resampling_and_wav() -> None:
    stereo = np.ones((2205, 2), dtype=np.float32) * 0.5
    mono = to_mono_float32(stereo)
    assert mono.ndim == 1
    assert mono.shape[0] == 2205

    resampled = resample_float32(mono, src_rate=22050, dst_rate=16000)
    assert abs(resampled.shape[0] - 1600) <= 2

    wav_bytes = encode_wav_bytes(float32_to_pcm16(resampled), sample_rate=16000, channels=1)
    assert wav_bytes[:4] == b"RIFF"


def test_piper_to_whisper_server_and_cli_roundtrip() -> None:
    settings = get_settings()
    tts = PiperTTS(settings)
    stt_moonshine = WhisperSTT(settings)
    stt_server = WhisperSTT(settings.model_copy(update={"stt_backend": "whisper"}))

    async def _run() -> tuple[str, str, str]:
        wav_22k = await tts.synthesize_to_wav_bytes("Velan, check system information.")
        with wave.open(io.BytesIO(wav_22k), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        samples_16k = resample_float32(samples, src_rate=rate, dst_rate=16000)
        wav_16k = encode_wav_bytes(float32_to_pcm16(samples_16k), sample_rate=16000, channels=1)

        # Test Moonshine v2 real-time backend
        await stt_moonshine.start()
        try:
            assert stt_moonshine._moonshine_ready is True
            moonshine_text = await stt_moonshine.transcribe_wav_bytes(wav_16k)
        finally:
            await stt_moonshine.stop()

        # Test persistent whisper-server mode
        await stt_server.start()
        try:
            assert stt_server._server_ready is True
            server_text = await stt_server.transcribe_wav_bytes(wav_16k)
        finally:
            await stt_server.stop()

        # Test CLI fallback mode
        cli_settings = settings.model_copy(update={"stt_backend": "whisper", "whisper_mode": "cli"})
        stt_cli = WhisperSTT(cli_settings)
        cli_text = await stt_cli.transcribe_wav_bytes(wav_16k)
        return moonshine_text, server_text, cli_text

    moon_txt, srv_txt, cli_txt = asyncio.run(_run())
    assert "velan" in moon_txt.lower() or "system" in moon_txt.lower()
    assert "velan" in srv_txt.lower() or "system" in srv_txt.lower()
    assert "velan" in cli_txt.lower() or "system" in cli_txt.lower()
