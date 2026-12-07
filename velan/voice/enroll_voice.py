"""Voice enrollment CLI: records 5 samples and builds the owner's CAM++ voiceprint."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

# Allow running directly as `python velan/voice/enroll_voice.py` from project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from velan.config import get_settings
from velan.voice.speaker_verifier import SpeakerVerifier

SAMPLE_RATE = 16000
DURATION = 5
NUM_SAMPLES = 5

SAMPLE_PROMPTS = [
    "Hey Velan, open WhatsApp and check my messages.",
    "Velan, open YouTube and play my favorite music.",
    "Hey Velan, what is my CPU and RAM usage right now?",
    "Velan... pause... continue... stop!",
    "Hey Velan, open Notepad and write a quick reminder.",
]


def record_sample(sample_number: int, output_dir: Path) -> bool:
    prompt_hint = SAMPLE_PROMPTS[(sample_number - 1) % len(SAMPLE_PROMPTS)]
    print(f"\nRecording {sample_number}/{NUM_SAMPLES}")
    print(f"Speak naturally at your normal mic distance (~5s), e.g.: \"{prompt_hint}\"")

    time.sleep(1)

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
    )
    sd.wait()

    rms = float(np.sqrt(np.mean(audio**2)))
    if rms < 0.005:
        print("Recording too quiet. Please try again.")
        return False

    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak * 0.9

    output_path = output_dir / f"sample_{sample_number}.wav"
    sf.write(str(output_path), audio, SAMPLE_RATE, subtype="PCM_16")
    print(f"Saved: {output_path}")
    return True


def build_voiceprint_from_recordings() -> Path:
    """Compute and save the CAM++ speaker voiceprint from enrollment WAV recordings."""
    settings = get_settings()
    wavs = sorted(settings.speaker_enrollment_dir.glob("*.wav"))
    if not wavs:
        raise FileNotFoundError(
            f"No enrollment WAV files found in {settings.speaker_enrollment_dir}"
        )

    verifier = SpeakerVerifier(settings)
    _, scores = verifier.enroll_from_wav_paths(wavs, output_path=settings.speaker_voiceprint_path)
    print(f"\nVoiceprint saved to: {settings.speaker_voiceprint_path}")
    for wav_path, score in zip(wavs, scores):
        print(f"  - {wav_path.name}: self-consistency={score:.4f}")
    print(f"  Threshold configured: {settings.speaker_similarity_threshold:.2f}")
    return settings.speaker_voiceprint_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Velan voice enrollment and voiceprint builder")
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Build voiceprint from existing WAV files in data/voice_enrollment without re-recording",
    )
    args = parser.parse_args()

    settings = get_settings()
    output_dir = settings.speaker_enrollment_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.build_only:
        print("=" * 45)
        print("       VELAN - VOICE ENROLLMENT")
        print("=" * 45)
        print("\nInstructions:")
        print("- Record in a quiet environment.")
        print("- Speak naturally in your normal voice.")
        print("- Avoid background music.")
        input("\nPress ENTER when ready...")

        sample = 1
        while sample <= NUM_SAMPLES:
            if record_sample(sample, output_dir):
                sample += 1

        print("\nEnrollment recordings completed!")
        print(f"Audio files saved in: {output_dir}")

    build_voiceprint_from_recordings()


if __name__ == "__main__":
    main()


#open whatsapp and send hell to thakadu meena
#open youtube and play veera song in telugu
#open bookmyshow and search for movies in tadipatri
#hello velan this is praneeth
#open notepad and write a note to buy groceries