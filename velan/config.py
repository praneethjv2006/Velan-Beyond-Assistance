"""Central configuration for Velan using pydantic-settings.

All paths default to the local D:\\Velan workspace and can be overridden
via environment variables or a .env file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class VelanSettings(BaseSettings):
    """Runtime settings tuned for low-latency CPU execution within 16 GB RAM."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        env_prefix="VELAN_",
        extra="ignore",
    )

    # Project paths
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    logs_dir: Path = PROJECT_ROOT / "logs"

    # LLM (Ollama) - tuned for fast CPU TTFT on 12-core/16-thread Intel + 16 GB RAM
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3.5:4b-q4_K_M"
    ollama_temperature: float = 0.2
    ollama_num_ctx: int = 3072
    ollama_num_predict: int = 160
    ollama_reasoning_num_predict: int = 448
    ollama_num_thread: int = 8
    ollama_keep_alive: str = "15m"
    ollama_reasoning: bool = False
    max_history_messages: int = 10
    fast_path_enabled: bool = True

    # Frequent WhatsApp contacts for phonetic STT auto-correction
    frequent_whatsapp_contacts: tuple[str, ...] = (
        "Manasa",
        "Maruthi",
        "Chill Vibes Club",
        "Rohit",
        "Prathvik",
        "Gowtham",
        "Akash",
        "Viswateja",
        "Suhasini",
    )

    # Desktop HUD App (native pywebview + FastAPI local bridge)
    ui_host: str = "127.0.0.1"
    ui_port: int = 8765
    ui_think_default: bool = False

    # Speech-to-Text (Moonshine v2 real-time ONNX + whisper.cpp fallback)
    stt_backend: Literal["moonshine", "whisper"] = "moonshine"
    moonshine_model_dir: Path = (
        PROJECT_ROOT / "velan" / "stt" / "models" / "sherpa-onnx-moonshine-base-en-quantized-2026-02-27"
    )
    moonshine_threads: int = 4
    whisper_mode: Literal["server", "cli"] = "server"
    whisper_cli_path: Path = PROJECT_ROOT / "whisper.cpp" / "build" / "bin" / "whisper-cli.exe"
    whisper_server_path: Path = PROJECT_ROOT / "whisper.cpp" / "build" / "bin" / "whisper-server.exe"
    whisper_server_host: str = "127.0.0.1"
    whisper_server_port: int = 8178
    whisper_model_path: Path = PROJECT_ROOT / "whisper.cpp" / "ggml-base.en.bin"
    whisper_threads: int = 8
    whisper_beam_size: int = 1
    whisper_best_of: int = 1
    whisper_audio_ctx: int = 512
    whisper_language: str = "en"
    whisper_initial_prompt: str = (
        "Velan, hey Velan, open YouTube, open WhatsApp, pause, continue, stop, "
        "Manasa, Maruthi, Chill Vibes Club, Rohit, Prathvik, Gowtham, Akash, Viswateja, Suhasini."
    )

    # Text-to-Speech (Piper)
    piper_model_path: Path = PROJECT_ROOT / "piper" / "voices" / "en_US-bryce-medium.onnx"
    piper_config_path: Path = PROJECT_ROOT / "piper" / "voices" / "en_US-bryce-medium.onnx.json"
    piper_length_scale: float = 0.95
    piper_volume: float = 1.0

    # Audio & VAD - neural Silero VAD + rolling onset buffer for fast real-time capture
    sample_rate: int = 16000
    block_duration_ms: int = 20
    vad_model_path: Path = PROJECT_ROOT / "velan" / "voice" / "models" / "silero_vad.onnx"
    silero_vad_threshold: float = 0.30
    vad_energy_multiplier: float = 2.5
    vad_min_rms: float = 0.012
    vad_silence_duration_s: float = 0.42
    vad_min_speech_s: float = 0.10
    vad_max_speech_s: float = 10.0
    vad_pre_buffer_s: float = 0.42
    input_device: int | None = None
    output_device: int | None = None

    # Wake word & Conversation UX
    wake_word: str = "velan"
    wake_word_enabled: bool = True
    follow_up_window_s: float = 20.0
    default_mode: Literal["voice", "text"] = "voice"

    # Speaker Verification (only respond to enrolled owner's voice)
    speaker_verify_enabled: bool = True
    speaker_model_path: Path = (
        PROJECT_ROOT / "velan" / "voice" / "models" / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
    )
    speaker_enrollment_dir: Path = PROJECT_ROOT / "data" / "voice_enrollment"
    speaker_voiceprint_path: Path = PROJECT_ROOT / "data" / "owner_voiceprint.npy"
    speaker_similarity_threshold: float = 0.40
    speaker_threads: int = 2

    # Persistence & Memory
    checkpoint_db_path: Path = PROJECT_ROOT / "data" / "velan_checkpoints.db"
    memory_db_path: Path = PROJECT_ROOT / "data" / "velan_memory.db"
    default_thread_id: str = "velan-main"

    # Optional semantic memory (lazy-loaded only if True)
    enable_semantic_memory: bool = False
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"

    # Interactive Browser Agent (Playwright using local Chrome/Edge)
    browser_headless: bool = False
    browser_timeout_ms: int = 15000
    browser_max_elements: int = 45

    # Safety & Permissions
    auto_approve_moderate: bool = True
    require_confirmation_for_destructive: bool = True
    protected_paths: tuple[str, ...] = Field(
        default=(
            r"C:\Windows",
            r"C:\Program Files",
            r"C:\Program Files (x86)",
            r"C:\ProgramData",
            r"C:\Users\Default",
        )
    )
    protected_processes: tuple[str, ...] = Field(
        default=(
            "system",
            "smss.exe",
            "csrss.exe",
            "wininit.exe",
            "services.exe",
            "lsass.exe",
            "svchost.exe",
            "winlogon.exe",
            "explorer.exe",
            "dwm.exe",
            "ollama.exe",
        )
    )

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        if self.enable_semantic_memory:
            self.chroma_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> VelanSettings:
    """Return configured settings and ensure runtime directories exist."""
    settings = VelanSettings()
    settings.ensure_directories()
    return settings
