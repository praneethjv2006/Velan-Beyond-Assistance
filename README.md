# Velan — Local Windows Voice AI Assistant

Velan is a local, privacy-focused Windows AI assistant. It listens to your voice, verifies that it is really you speaking, runs desktop/browser tasks, remembers facts in SQLite, and searches Google AI Mode (with web fallback) when it needs live info — all tuned to run smoothly on CPU with 16 GB RAM.

---

## Models Used

- **LLM:** `qwen3.5:4b-q4_K_M` via local **Ollama** (handles reasoning, tool calling, and answers).
- **Speech-to-Text (STT):** **Moonshine v2 Base Quantized** (`sherpa-onnx-moonshine-base-en-quantized-2026-02-27`, fast primary ONNX model) + **`whisper.cpp`** (`ggml-base.en.bin` via warm `whisper-server.exe` / `whisper-cli.exe` fallback).
- **Voice Activity Detection (VAD):** **Silero VAD** (`silero_vad.onnx`) to detect real speech vs. background noise.
- **Speaker Verification:** **3D-Speaker CAM++** (`3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`) to allow only the enrolled owner's voice.
- **Text-to-Speech (TTS):** **Piper TTS** (`en_US-bryce-medium.onnx`) for fast offline voice replies.

---

## Tech Stack

- **Core & Agent:** Python 3.12, LangGraph (`StateGraph` + `AsyncSqliteSaver`), LangChain Ollama, Pydantic Settings.
- **Audio & Voice:** `sounddevice`, `soundfile`, `sherpa-onnx`, `piper-tts`, `whisper.cpp`, `numpy`.
- **Memory & Storage:** SQLite (WAL mode for conversation checkpoints & remembered facts), optional ChromaDB (`VELAN_ENABLE_SEMANTIC_MEMORY=true`).
- **Windows Automation:** `PyAutoGUI`, `PyGetWindow`, `pycaw` (volume), `psutil`, `Send2Trash` (safe delete), `uiautomation` (WhatsApp Desktop UI).
- **Web & Search:** Playwright (Chrome/Edge), Google AI Mode (`udm=50`), `httpx`, `ddgs`.
- **CLI & Tests:** `rich`, `pytest`.

---

## Key Features

- **Owner-Only Voice Gate:** Ignores background voices and only responds when your enrolled voiceprint matches.
- **Real-Time Voice Control:** While Velan is running a task, say `pause` / `wait` to pause, `continue` / `resume` to continue, or `stop` / `cancel` to abort immediately.
- **Live Speech Injection:** If you speak new instructions while Velan is already working, it adds them directly to the current run instead of waiting until the end.
- **WhatsApp Top-2 Matching:** When sending a WhatsApp message, if a contact name is ambiguous, Velan reads out the top 1–2 matches and lets you pick `"first"`, `"second"`, or the contact name before confirming send.
- **Google AI Mode + Backup Search:** Uses Google AI Mode (including follow-ups) for live questions, with automatic parallel fallback to regular web search and page extraction if blocked or unavailable.
- **4-Level Safety Policy (`velan/tools/safety.py`):**
  - **SAFE:** Read-only checks (system info, files, volume, windows, web search).
  - **MODERATE:** Auto-approved reversible actions (opening apps, setting volume, saving facts).
  - **DESTRUCTIVE:** Pauses with LangGraph `interrupt()` and asks `"yes"` / `"no"` (closing apps/windows, deleting to Recycle Bin, overwriting files, dangerous hotkeys, forgetting facts).
  - **BLOCKED:** Never touches critical Windows/Ollama processes or system folders (`C:\Windows`, `C:\Program Files`, etc.).

---

## Setup (First Time)

1. **Install Python 3.12** (if MSYS2 Python is earlier on `PATH`, use the full Python 3.12 path or `.\run_velan.ps1`).
2. **Pull the Ollama model:**
   ```powershell
   ollama pull qwen3.5:4b-q4_K_M
   ollama list
   ```
3. **Install dependencies:**
   ```powershell
   C:\Users\1pran\AppData\Local\Programs\Python\Python312\python.exe -m pip install -r D:\Velan\requirements.txt
   ```
4. **Optional `.env`:** Copy `.env.example` to `.env` if you want to tweak wake word, thresholds, threads, or paths.
5. **Enroll your voice (recommended before first voice run):**
   ```powershell
   C:\Users\1pran\AppData\Local\Programs\Python\Python312\python.exe -m velan.main --enroll-voice
   ```
   *Records 5 short mic samples and saves `data/owner_voiceprint.npy` so Velan recognizes your voice.*

---

## How to Run (and What Each Command Means)

Run all commands from `D:\Velan`:

- **Standard Voice Mode (default):**
  ```powershell
  .\run_velan.ps1
  # same as: .\run_velan.ps1 -Voice  or  .\run_velan.ps1 -Mode voice
  ```
  *Starts mic listening with the `"velan"` wake word (+ 20s follow-up window), speaker verification, and Piper voice output.*

- **Text Mode (no microphone needed):**
  ```powershell
  .\run_velan.ps1 -Text
  # same as: .\run_velan.ps1 -Mode text
  ```
  *Lets you type commands in the terminal — great for quick testing.*

- **Hands-Free Without Wake Word:**
  ```powershell
  .\run_velan.ps1 -NoWakeWord
  ```
  *Listens continuously so you don't have to say `"velan"` before every command.*

- **Skip Speaker Verification:**
  ```powershell
  .\run_velan.ps1 -NoSpeakerVerify
  ```
  *Lets any speaker talk to Velan (turns off the owner voiceprint check).*

- **Silent Output (No Voice Reply):**
  ```powershell
  .\run_velan.ps1 -NoTTS
  ```
  *Prints replies in the terminal only without speaking via Piper TTS.*

- **Use a Specific Thread or Fresh Session:**
  ```powershell
  .\run_velan.ps1 -Thread study-notes
  ```
  *Resumes or creates a named conversation thread (default is `velan-main`).*
  ```powershell
  C:\Users\1pran\AppData\Local\Programs\Python\Python312\python.exe -m velan.main --new-session
  ```
  *Starts a brand-new chat history while still keeping your saved long-term facts in SQLite.*

- **Re-enroll Your Voice Anytime:**
  ```powershell
  C:\Users\1pran\AppData\Local\Programs\Python\Python312\python.exe -m velan.main --enroll-voice
  ```
  *Replaces your stored voiceprint if you change mics or want better accuracy.*

---

## Important Optimizations (Why It Feels Fast on CPU)

- **Audio & Voice Pipeline:**
  - **Silero VAD + Pre-Buffer:** Processes `20 ms` mic frames with a `0.42 s` pre-buffer (so the start of words isn't cut off) and `0.42 s` end-silence hang time to react quickly after you stop talking.
  - **Moonshine v2 + Warm Whisper Fallback:** Moonshine v2 quantized ONNX transcribes locally with 4 threads; if falling back to `whisper.cpp`, a persistent `whisper-server.exe` stays loaded in RAM with greedy decoding (`-bo 1 -bs 1`, `8` threads).
  - **Fast Speaker Gate:** CAM++ ONNX checks speaker similarity on CPU in ~30–75 ms before invoking the LLM.

- **LLM Speed & Tool Scoping (`registry.py`, `fast_path.py`, `graph.py`):**
  - **Zero-LLM Fast Path:** Common commands (time, volume, media keys, opening known apps/sites, quick YouTube/Google searches) run directly in milliseconds without calling Ollama.
  - **Smart Tool Binding:** Casual chat binds `0` tools; focused tasks (like web search or files) bind only the few matching tools (e.g., `4` tools for online search instead of all tools), cutting CPU prompt-prefill time.
  - **KV-Cache & Streaming:** Keeps a stable system prompt prefix, disables slow reasoning mode (`num_ctx=3072`, `num_predict=160`, `num_thread=8`), pre-warms Ollama in parallel during startup, and streams finished sentences into Piper TTS while the LLM is still generating.

- **Google AI Mode & Web Search (`browser_agent.py`, `web_verifier.py`):**
  - **Lightweight Polling:** Uses a tiny `_PROBE_AI_MODE_JS` check every `0.15 s` (up to `6.0 s`) while AI Mode streams instead of serializing the whole DOM on every tick, and extracts cleanly once stabilized.
  - **Speculative Parallel Fallback:** Starts `fallback_web_search_and_extract` (pooled `httpx` Bing + `ddgs` fallback) in parallel and cancels it if AI Mode succeeds — so fallback adds zero extra wait if AI Mode blocks or times out.
  - **Compact Context for Qwen 3.5 4B:** Strips Google nav chrome, caps AI Mode output (`950` chars, max `2` links), and trims fallback pages (`3` candidates, `600` chars each) so the LLM summarizes quickly.

- **System & Memory (`sqlite_store.py`, `apps_web.py`, `files_system.py`):**
  - Persistent SQLite WAL connection + in-memory fact cache, one-time Start Menu `.lnk` shortcut cache, and primed `psutil` CPU stats.

---

## Running Tests

Run the full offline/mocked test suite (without requiring a live Ollama model server):

```powershell
C:\Users\1pran\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests -k "not live_ollama" -v
```

Run everything including the live Ollama integration test (make sure `ollama` is running):

```powershell
C:\Users\1pran\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests -v
```

---

## Project Structure

```text
D:\Velan\
├── velan\
│   ├── config.py                  # Pydantic settings, paths, CPU tuning
│   ├── main.py                    # CLI flags, parallel startup, voice & text loops
│   ├── audio\                     # Mic capture, Silero VAD, WAV resampling
│   ├── voice\                     # Voice enrollment & CAM++ speaker verifier
│   ├── stt\                       # Moonshine v2 ONNX + whisper.cpp server/CLI
│   ├── tts\                       # Streaming Piper TTS playback
│   ├── memory\                    # SQLite fact memory + optional ChromaDB
│   ├── tools\                     # Safety policy, apps, desktop, WhatsApp, web & AI Mode
│   └── agent\                     # LangGraph agent, fast-path, prompts, execution control
├── tests\                         # Pytest unit & integration tests
├── piper\voices\                  # Piper voice models (.onnx + .json)
├── whisper.cpp\                   # whisper.cpp binaries & model
├── data\                          # SQLite DBs & voiceprint (auto-created)
├── logs\                          # Runtime logs (auto-created)
├── requirements.txt
├── .env.example
└── run_velan.ps1                  # PowerShell launcher script
```
