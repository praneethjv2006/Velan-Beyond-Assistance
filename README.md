# Velan — Local Voice-Controlled Windows AI Assistant

A 100% local, privacy-preserving Windows voice assistant powered by **Qwen 3.5 4B (Q4)** via Ollama, **whisper.cpp** (`ggml-tiny.en.bin`), **Piper TTS** (`en_US-bryce-medium.onnx`), **LangGraph** with **SQLite Checkpointer**, and Windows desktop automation (`PyAutoGUI`, `pycaw`, `PyGetWindow`, `psutil`, `Send2Trash`).

## Architecture & Folder Structure

```text
D:\Velan\
├── velan\
│   ├── __init__.py
│   ├── config.py                  # Pydantic settings, paths, 16 GB RAM CPU tuning
│   ├── main.py                    # Async voice & text CLI loops + preflight checks
│   ├── audio\
│   │   ├── listener.py            # Continuous mic input, adaptive RMS VAD, wake word
│   │   └── wav_utils.py           # Mono/16kHz resampling and PCM16 WAV helpers
│   ├── stt\
│   │   └── whisper_stt.py         # Persistent whisper-server.exe + greedy CLI fallback
│   ├── tts\
│   │   └── piper_tts.py           # In-process PiperVoice with chunk/sentence streaming
│   ├── voice\
│   │   ├── enroll_voice.py        # Records 5 voice samples & builds owner_voiceprint.npy
│   │   └── speaker_verifier.py    # 3D-Speaker CAM++ ONNX owner-only voice gate (~30-75ms CPU)
│   ├── memory\
│   │   ├── sqlite_store.py        # Persistent WAL SQLite connection + fact cache
│   │   └── semantic_store.py      # Optional ChromaDB vector memory (lazy-loaded)
│   ├── tools\
│   │   ├── safety.py              # SAFE / MODERATE / DESTRUCTIVE / BLOCKED policy
│   │   ├── apps_web.py            # Open/close apps (cached Start Menu), websites, YouTube
│   │   ├── web_verifier.py        # Official-website search & domain verification
│   │   ├── browser_agent.py       # Playwright Chrome/Edge interactive DOM navigation & filters
│   │   ├── desktop_control.py     # Keyboard, mouse, volume (pycaw), media keys, windows, write_in_app
│   │   ├── messaging.py           # WhatsApp Desktop UIA contact search, draft & confirmed send
│   │   ├── files_system.py        # Files/folders (Recycle Bin via Send2Trash), sys info
│   │   ├── memory_tools.py        # remember_fact, recall_facts, forget_fact
│   │   └── registry.py            # Context-aware tool subsetting for low-latency CPU prefill
│   └── agent\
│       ├── state.py               # VelanState TypedDict
│       ├── prompts.py             # Compact voice-friendly prompt + dynamic memory
│       ├── fast_path.py           # Zero-LLM fast-path for safe single-step commands
│       └── graph.py               # LangGraph StateGraph, AsyncSqliteSaver, streaming & warmup
├── tests\
│   ├── test_config_and_safety.py
│   ├── test_fast_path.py
│   ├── test_main.py
│   ├── test_stt_tts.py
│   ├── test_memory.py
│   ├── test_tools.py
│   └── test_agent_integration.py
├── piper\voices\                  # en_US-bryce-medium.onnx (+ .json)
├── whisper.cpp\                   # Built whisper-cli.exe + ggml-tiny.en.bin
├── data\                          # Runtime SQLite DBs (created automatically)
├── logs\                          # Runtime logs (created automatically)
├── requirements.txt
├── .env.example
└── run_velan.ps1
```

## Windows Setup Instructions

### 1. Prerequisites
- **Python 3.12** (`C:\Users\1pran\AppData\Local\Programs\Python\Python312\python.exe`)
  > **Note:** If MSYS2 Python appears earlier on your `PATH`, launch with the Python 3.12 path above or via `.\run_velan.ps1`.
- **Ollama** installed and running locally with Qwen 3.5 4B Q4 pulled:
  ```powershell
  ollama pull qwen3.5:4b-q4_K_M
  ollama list
  ```
- **whisper.cpp** built at `D:\Jarvis\whisper.cpp\build\bin\whisper-cli.exe` with model `D:\Jarvis\whisper.cpp\ggml-tiny.en.bin`.
- **Piper voice** at `D:\Jarvis\piper\voices\en_US-bryce-medium.onnx` and `.onnx.json`.

### 2. Install Python Dependencies
```powershell
C:\Users\1pran\AppData\Local\Programs\Python\Python312\python.exe -m pip install -r D:\Jarvis\requirements.txt
```

### 3. Configure Environment (Optional)
Copy `.env.example` to `.env` if you want to customize wake word, VAD sensitivity, thread count, or enable optional ChromaDB semantic memory (`VELAN_ENABLE_SEMANTIC_MEMORY=true` after `pip install chromadb`).

### 4. Run Velan
- **Voice mode (default, with `"Velan"` wake word + 20s follow-up window):**
  ```powershell
  .\run_velan.ps1
  # or explicitly:
  .\run_velan.ps1 -Voice
  .\run_velan.ps1 -Mode voice
  ```
- **Voice mode without wake word (continuous direct conversation):**
  ```powershell
  .\run_velan.ps1 -NoWakeWord
  ```
- **Text CLI mode (great for testing without a mic):**
  ```powershell
  .\run_velan.ps1 -Text
  # or:
  .\run_velan.ps1 -Mode text
  ```
- **Live execution control while operations run:**
  Velan continues listening while executing tasks. Say (or type in text mode) `pause`, `pause velan`, `wait`, or `wait velan` to pause; `continue`, `continue velan`, or `resume` to resume; and `stop`, `stop velan`, or `cancel` to stop the active operation.
- **Start a fresh conversation thread (keeps long-term facts in SQLite):**
  ```powershell
  C:\Users\1pran\AppData\Local\Programs\Python\Python312\python.exe -m velan.main --new-session
  ```
- **Speaker verification & voice enrollment:**
  ```powershell
  # Run Velan with owner-only speaker verification active
  .\run_velan.ps1

  # Re-enroll your voice anytime
  C:\Users\1pran\AppData\Local\Programs\Python\Python312\python.exe -m velan.main --enroll-voice

  # Temporarily bypass speaker verification
  .\run_velan.ps1 --no-speaker-verify
  ```

## Safety & Permissions

Velan classifies every tool call in `velan/tools/safety.py`:
- **SAFE**: Read-only queries (`get_system_info`, `list_directory`, `read_text_file`, `get_volume`, `list_windows`, `recall_facts`, web searches).
- **MODERATE**: Reversible desktop/file actions (`open_application`, `set_volume`, `create_folder`, `remember_fact`).
- **DESTRUCTIVE (Requires Confirmation)**: Closing apps (`close_application`), closing windows, moving files to Recycle Bin (`delete_to_recycle_bin`), overwriting files, dangerous hotkeys (`alt+f4`), or forgetting stored facts. LangGraph pauses with `interrupt()` and asks you `"yes"` or `"no"` before running.
- **BLOCKED**: Terminating critical Windows/Ollama processes or modifying `C:\Windows`, `C:\Program Files`, or drive roots.

## Running Tests
```powershell
C:\Users\1pran\AppData\Local\Programs\Python\Python312\python.exe -m pytest D:\Jarvis\tests -v
```

## Latency & Performance Optimizations

Every stage of the pipeline is tuned for low-latency local CPU execution within 16 GB RAM:

1. **Speech-to-Text (`whisper.cpp` — 2,410 ms → 831 ms on a 2 s clip, ~2.9× faster)**
   - Runs a persistent `whisper-server.exe` (`VELAN_WHISPER_MODE=server`) over a pooled keep-alive `httpx.AsyncClient` so the 77 MB `ggml-tiny.en.bin` model stays warm in RAM with zero temp-file disk I/O (falling back automatically to `whisper-cli.exe`).
   - Uses greedy decoding (`-bo 1 -bs 1`), 8 threads (`-t 8`), and a bounded audio encoder context (`-ac 512` for utterances up to ~10 s, automatically switching to `-ac 0` in CLI fallback for longer audio files).
   - Tuned VAD hangover silence (`VELAN_VAD_SILENCE_DURATION_S=0.55`, 20 ms blocks) to cut ~350 ms of dead wait after speech stops.

2. **Web Search & Official-Site Verification (`web_verifier.py` — 22,184 ms → 1,770 ms, ~12.5× faster)**
   - Replaced sequential multi-engine `DDGS` fallback chains (which triggered ~12.6 s third-party timeouts) with a single pooled keep-alive `httpx.AsyncClient` Bing HTML query (`_bing_html_search`) that decodes `u=a1...` base64 redirect URLs locally in-process, falling back to `DDGS(timeout=3)` only if needed.

3. **Interactive Browser DOM Snapshots (`browser_agent.py` — 423 ms → 3.9 ms warm inspect, ~108× faster)**
   - Removed the hardcoded 400 ms post-load sleep (`settle_s=0.05` on actions, `0.0` on `inspect_page`), added fast Chrome launch flags (`--no-first-run`, `--no-default-browser-check`, `--disable-extensions`), and fast-skipped `getComputedStyle` on hidden DOM nodes (`offsetParent === null`).

4. **LLM Prefill, Tool Scoping & Streaming (`registry.py`, `graph.py`, `prompts.py`, `fast_path.py`)**
   - **Zero-tool casual routing & intent-scoped tools**: `select_tools_for_messages()` binds `0` tools on pure conversational turns (cutting casual time-to-first-sentence from **20,303 ms → 6,088 ms**, ~3.3× faster) and binds only matching domain tools on action turns (e.g. **4 tools / 588 prompt tokens** instead of 11–25 tools / 1,100–1,923 tokens, cutting browser turn latency from **31,317 ms → 16,407 ms**).
   - **Zero-LLM Fast Path**: `try_fast_path()` executes unambiguous single-step safe/moderate commands (time, date, volume, media keys, known app/site shortcuts, Google/YouTube search) in milliseconds without invoking the LLM.
   - **KV-Cache & Bound-Tool Caching**: Keeps a static top system prompt prefix (date-only instead of per-minute timestamps), caches `llm.bind_tools(...)` per tool-set key, pre-warms `qwen3.5:4b-q4_K_M` concurrently at startup (`num_thread=8`, `num_ctx=3072`, `num_predict=160`, `reasoning=False`), and streams completed sentences into Piper TTS while Ollama is still generating.

5. **TTS, SQLite & Tools (`piper_tts.py`, `sqlite_store.py`, `files_system.py`, `apps_web.py`)**
   - `PiperTTS` streams `AudioChunk` PCM frames directly to `sounddevice.OutputStream` and overlaps synthesis of sentence $N+1$ while sentence $N$ plays.
   - `SQLiteMemoryStore` reuses a persistent WAL-mode `aiosqlite` connection with an in-memory fact cache.
   - `psutil.cpu_percent(interval=None)` is primed at import (removing a 200 ms sleep), and Windows Start Menu `.lnk` shortcuts are indexed once and cached in memory.

