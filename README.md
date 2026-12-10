# Velan — Local Windows Voice AI Assistant

Velan is a local, privacy-focused Windows AI assistant. It listens to your voice, verifies that it is really you speaking, runs desktop/browser tasks, remembers facts in SQLite, and searches Google AI Mode (with web fallback) when it needs live info — all tuned to run smoothly on CPU with 16 GB RAM.

---

## Models Used

- **LLM (with Built-In Vision):** `qwen3.5:4b-q4_K_M` via local **Ollama** (handles reasoning, tool calling, answers, and on-demand visual screen analysis via its built-in CLIP vision).
- **Screen OCR:** **Windows WinRT Media OCR** (`winrt-Windows.Media.Ocr`, ~120–150 ms CPU) with **RapidOCR ONNX** (`rapidocr-onnxruntime`) fallback.
- **Speech-to-Text (STT):** **Moonshine v2 Base Quantized** (`sherpa-onnx-moonshine-base-en-quantized-2026-02-27`, fast primary ONNX model) + **`whisper.cpp`** (`ggml-base.en.bin` via warm `whisper-server.exe` / `whisper-cli.exe` fallback).
- **Voice Activity Detection (VAD):** **Silero VAD** (`silero_vad.onnx`) to detect real speech vs. background noise.
- **Speaker Verification:** **3D-Speaker CAM++** (`3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`) to allow only the enrolled owner's voice.
- **Text-to-Speech (TTS):** **Piper TTS** (`en_US-bryce-medium.onnx`) for fast offline voice replies.

---

## Tech Stack

- **Core & Agent:** Python 3.12, LangGraph (`StateGraph` + `AsyncSqliteSaver`), LangChain Ollama, Pydantic Settings.
- **Audio & Voice:** `sounddevice`, `soundfile`, `sherpa-onnx`, `piper-tts`, `whisper.cpp`, `numpy`.
- **Memory & Storage:** SQLite (WAL mode for conversation checkpoints, remembered facts, and saved multi-step routines), optional ChromaDB (`VELAN_ENABLE_SEMANTIC_MEMORY=true`).
- **Windows Automation & Screen:** `PyAutoGUI`, `PyGetWindow`, `pycaw` (volume), `psutil`, `Send2Trash` (safe delete), `uiautomation` (WhatsApp Desktop & UI tree), `mss` + `Pillow` + WinRT OCR (screen capture & click-by-ID).
- **Web & Search:** Playwright (Chrome/Edge), Google AI Mode (`udm=50`), `httpx`, `ddgs`.
- **CLI & Tests:** `rich`, `pytest`.

---

## Key Features

- **Owner-Only Voice Gate:** Ignores background voices and only responds when your enrolled voiceprint matches.
- **Real-Time Barge-In & Voice Control:** Mic stays active while Velan speaks answers — say `pause` / `wait` to halt speech immediately, `continue` / `resume` to continue, or `stop` / `cancel` to abort. Speaking a correction mid-answer (like `"wait, wrong movie, correct movie is ..."`) cuts off stale audio and re-runs the LLM with your new input + existing context.
- **Screen Reader & Click-by-ID (`read_screen`, `screen_click`):** Reads your active window (VS Code currently opened file, tabs, expanded/collapsed folders, icons, errors, or YouTube video titles) and clicks/opens visible items directly without spawning duplicate windows.
- **Project/Folder Finder & File Summarizer (`find_path`, `open_local_path`, `read_text_file`):** Searches local drives for project/folder names (e.g., `"Open Projects folder in a new VS Code window"`), opens files, and reads/summarizes named files or `"current"` open editor files in plain English.
- **User-Trained Multi-Step Fast Path (`save_routine`, `list_routines`, `delete_routine`):** Run any multi-step task once and say `"save that as study mode"` (or teach directly with `"when I say ..."`). Saying `"study mode"` or `"start study mode"` later replays all validated steps in < 1 second with **zero LLM calls** (use `/routines` in text mode to inspect).
- **Standalone J.A.R.V.I.S. Desktop HUD App (`--ui`, `velan/ui/`):** Opens a native Windows desktop app (`pywebview` + Edge WebView2, zero browser window) with a custom taskbar & system-tray icon, live GPT-style LLM thinking process stream, real-time tool action cards, and synchronized **Start / Pause / Continue / Stop** buttons (clickable or voice-controlled).
- **Proactive Background Alerts & Timers (`execution.py`, `main.py`):** Supports instant zero-LLM timers (`"set a timer for 5 minutes"`, `"remind me in 30 seconds to..."`, `"list timers"`, `"cancel timer"`) plus lightweight background monitoring that notifies you automatically when a timer expires, battery drops below `15%` (unplugged), or a browser/large download completes in `Downloads`.
- **WhatsApp Top-2 Matching:** When sending a WhatsApp message, if a contact name is ambiguous, Velan reads out the top 1–2 matches and lets you pick `"first"`, `"second"`, or the contact name before confirming send.
- **Google AI Mode + Backup Search:** Uses Google AI Mode (including follow-ups) for live questions, with automatic parallel fallback to regular web search and page extraction if blocked or unavailable.
- **4-Level Safety Policy (`velan/tools/safety.py`):**
  - **SAFE:** Read-only checks (system info, files, `find_path`, `read_screen`, `list_routines`, volume, windows, web search).
  - **MODERATE:** Auto-approved reversible actions (opening apps/paths, `screen_click`, setting volume, saving facts/routines — with confirmation escalation on risky clicks like `"Pay Now"`).
  - **DESTRUCTIVE:** Pauses with LangGraph `interrupt()` and asks `"yes"` / `"no"` (closing apps/windows, deleting to Recycle Bin, overwriting files, dangerous hotkeys, forgetting facts, deleting routines).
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

- **Native Desktop HUD App (J.A.R.V.I.S. Interface + Taskbar Icon):**
  ```powershell
  .\run_velan.ps1 -UI
  # or: C:\Users\1pran\AppData\Local\Programs\Python\Python312\pythonw.exe D:\Velan\launch_velan_hud.pyw
  ```
  *Opens Velan as a standalone native desktop app (no browser or terminal window) with live thinking, tool badges, tray menu, and Start / Pause / Continue / Stop controls.*

- **Install Windows Taskbar / Desktop Icon Shortcut (One Time):**
  ```powershell
  .\install_velan_shortcut.ps1
  ```
  *Creates a `Velan AI` shortcut with its custom glowing icon on your Desktop and Start Menu — right-click it → **Show more options → Pin to taskbar**.*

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
  *Lets you type commands in the terminal — includes `/facts`, `/routines`, `/history`, and `/exit` commands.*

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

- **LLM Speed, Routines & Tool Scoping (`registry.py`, `fast_path.py`, `graph.py`):**
  - **Zero-LLM Fast Path + Custom Routines:** Common commands (time, volume, media keys, opening apps/sites/visible screen files/folders) and your saved SQLite multi-step routines (`"save that as study mode"`) execute directly with zero Ollama calls.
  - **Parallel Safe Tool Execution:** When the LLM calls multiple independent read-only/safe tools in one turn (e.g., `read_text_file` + `get_system_info`), `safe_tools_node` runs them concurrently with `asyncio.gather` while preserving message order and stopping cleanly on user interrupt.
  - **Smart Tool Binding & History Trimming:** Casual chat binds `0` tools; focused tasks bind only matching domain tools, and `select_recent_window` compacts long `ToolMessage` outputs from prior turns so CPU prefill stays fast.
  - **KV-Cache & Streaming:** Keeps a stable system prompt prefix, disables slow reasoning mode (`num_ctx=3072`, `num_predict=160`, `num_thread=8`), pre-warms Ollama in parallel during startup, and streams finished sentences into Piper TTS while the LLM is still generating.

- **Screen Capture & OCR (`screen_reader.py`, `files_system.py`):**
  - **WinRT OCR + Parallel UIA (~150–300 ms):** Replaced ~5 s RapidOCR default with in-process Windows Media OCR + parallel UIA DFS, column-gap splitting, Per-Monitor DPI awareness, and `ImageGrab`/`PrintWindow` fallbacks.
  - **Clean Layout & Large-File Outline Slicing:** Filters gutter line numbers and caption buttons so VS Code files/tabs/folders fit cleanly, and `read_text_file` keeps intro + middle `def`/`class` outline + file tail for fast summarization.

- **Google AI Mode & Web Search (`browser_agent.py`, `web_verifier.py`):**
  - **Lightweight Polling:** Uses a tiny `_PROBE_AI_MODE_JS` check every `0.15 s` (up to `6.0 s`) while AI Mode streams instead of serializing the whole DOM on every tick, and extracts cleanly once stabilized.
  - **Speculative Parallel Fallback:** Starts `fallback_web_search_and_extract` (pooled `httpx` Bing + `ddgs` fallback) in parallel and cancels it if AI Mode succeeds — so fallback adds zero extra wait if AI Mode blocks or times out.
  - **Compact Context for Qwen 3.5 4B:** Strips Google nav chrome, caps AI Mode output (`950` chars, max `2` links), and trims fallback pages (`3` candidates, `600` chars each) so the LLM summarizes quickly.

- **System, Caching & Memory (`sqlite_store.py`, `apps_web.py`, `files_system.py`, `browser_agent.py`, `execution.py`, `main.py`):**
  - **Persistent SQLite WAL & In-Memory Caches:** Keeps one persistent SQLite connection with an in-memory fact/routine cache, a Start Menu `.lnk` shortcut cache, and primed `psutil` CPU stats.
  - **Path & Verified-URL Cache Across Turns:** Saves resolved folder/file locations (`path_cache`) and verified official website URLs (`verified_url_cache`, 7-day TTL) in SQLite so repeat lookups avoid rescanning drives or re-searching Bing, and automatically invalidates paths if moved, renamed, or deleted.
  - **Proactive Background Event Injection (`ExecutionController` + `ProactiveEventMonitor`):** Polls `psutil.sensors_battery` and `Downloads` every `5 s` at near-zero CPU and schedules async `asyncio` timers. When an event fires, `inject_background_event` feeds it live into an active turn or wakes the idle `command_queue` without interrupting confirmation prompts.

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
│   ├── memory\                    # SQLite facts, routines & optional ChromaDB
│   ├── tools\                     # Safety policy, apps, desktop, screen reader, routines, WhatsApp, web & AI Mode
│   ├── ui\                        # FastAPI/WebSocket bridge, pywebview native desktop app, J.A.R.V.I.S. HUD assets
│   └── agent\                     # LangGraph agent, fast-path, prompts, execution control
├── tests\                         # Pytest unit & integration tests
├── piper\voices\                  # Piper voice models (.onnx + .json)
├── whisper.cpp\                   # whisper.cpp binaries & model
├── data\                          # SQLite DBs & voiceprint (auto-created)
├── logs\                          # Runtime logs (auto-created)
├── requirements.txt
├── .env.example
├── launch_velan_hud.pyw           # Windowless native desktop HUD launcher
├── install_velan_shortcut.ps1     # Creates Desktop/Start Menu shortcut for Taskbar pin
└── run_velan.ps1                  # PowerShell launcher script
```
