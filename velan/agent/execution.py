"""Execution control (pause, resume, stop) and voice/text control-command parsing."""

from __future__ import annotations

import asyncio
import contextvars
import os
from pathlib import Path
import re
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Literal, Optional

import psutil

from velan.audio.listener import _VELAN_PHONETIC_VARIANTS

PROACTIVE_EVENT_PREFIX = "__VELAN_EVENT__::"
_TEMP_DOWNLOAD_EXTS = frozenset({".crdownload", ".part", ".tmp", ".opdownload", ".download"})

ControlAction = Literal["pause", "resume", "stop"]
ExecutionStatus = Literal["idle", "running", "paused", "stopping"]

_PAUSE_PHRASES = frozenset(
    {
        "pause",
        "pause it",
        "pause that",
        "pause work",
        "pause operation",
        "pause this",
        "pause for a second",
        "pause for a moment",
        "wait",
        "wait a second",
        "wait a sec",
        "wait a moment",
        "wait a minute",
        "wait please",
        "one second",
        "one sec",
        "one moment",
        "hold on",
        "hang on",
        "just a second",
        "just a moment",
        "stop for a second",
        "freeze",
    }
)

_RESUME_PHRASES = frozenset(
    {
        "continue",
        "continue it",
        "continue that",
        "continue work",
        "continue working",
        "continue operation",
        "resume",
        "resume it",
        "resume that",
        "resume work",
        "resume working",
        "resume operation",
        "unpause",
        "go ahead",
        "carry on",
        "keep going",
        "proceed",
        "go on",
        "start again",
        "you can continue",
    }
)

_STOP_PHRASES = frozenset(
    {
        "stop",
        "stop it",
        "stop that",
        "stop work",
        "stop working",
        "stop this",
        "stop now",
        "stop operation",
        "stop doing that",
        "cancel",
        "cancel it",
        "cancel that",
        "cancel work",
        "cancel this",
        "cancel operation",
        "never mind",
        "nevermind",
        "forget it",
        "abort",
        "abort it",
        "abort that",
    }
)

_EXIT_PHRASES = frozenset(
    {
        "exit",
        "quit",
        "bye",
        "bye velan",
        "goodbye",
        "stop listening",
        "shut down velan",
        "sleep velan",
    }
)


class OperationStoppedError(Exception):
    """Raised when the user stops or cancels the currently executing operation."""


def format_proactive_event(event_text: str, source: str = "system") -> str:
    """Encode a proactive background event for the idle command queue."""
    clean_source = re.sub(r"[^a-z0-9_\-]", "", (source or "system").strip().lower()) or "system"
    return f"{PROACTIVE_EVENT_PREFIX}{clean_source}::{event_text.strip()}"


def parse_proactive_event(item: Optional[str]) -> Optional[tuple[str, str]]:
    """Decode a proactive background event queued on the idle command queue."""
    if not item or not item.startswith(PROACTIVE_EVENT_PREFIX):
        return None
    rest = item[len(PROACTIVE_EVENT_PREFIX) :]
    if "::" not in rest:
        return ("system", rest.strip())
    source, text = rest.split("::", 1)
    return (source.strip() or "system", text.strip())


def _format_duration(seconds: float) -> str:
    total = max(1, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours} hour" + ("" if hours == 1 else "s"))
    if minutes:
        parts.append(f"{minutes} minute" + ("" if minutes == 1 else "s"))
    if secs or not parts:
        parts.append(f"{secs} second" + ("" if secs == 1 else "s"))
    return " ".join(parts)


def _format_bytes_short(num_bytes: int) -> str:
    value = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{int(value)} {unit}" if unit in {"B", "KB"} else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _wake_word_alternation(wake_word: str) -> str:
    ww = wake_word.strip().lower()
    if ww == "velan":
        return "(?:" + "|".join(re.escape(v) for v in _VELAN_PHONETIC_VARIANTS) + ")"
    return re.escape(ww)


def classify_execution_control(
    transcript: str,
    wake_word: str = "velan",
) -> tuple[Optional[ControlAction], bool]:
    """Classify a transcript as a pause/resume/stop control command.

    Returns (action_or_None, had_wake_word). Supports wake words before or after the
    command (e.g., 'pause velan', 'velan pause', 'wait velan', 'continue', 'stop').
    """
    raw = transcript.strip()
    if not raw:
        return None, False

    normalized = re.sub(r"[^\w\s']", " ", raw.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized or normalized in _EXIT_PHRASES:
        return None, False

    ww_alt = _wake_word_alternation(wake_word)
    had_wake_word = False

    # Strip optional leading greeting/wake word: "hey velan pause" / "velan wait"
    m_lead = re.match(
        rf"^(?:(?:hey|ok|okay|hi|yo|please)\s+)*\b{ww_alt}\b(?:\s+please)?\s+(.+)$",
        normalized,
    )
    if m_lead:
        had_wake_word = True
        normalized = m_lead.group(1).strip()
    else:
        # Strip optional trailing wake word: "pause velan" / "wait velan please"
        m_trail = re.match(
            rf"^(.+?)\s+(?:please\s+)?\b{ww_alt}\b(?:\s+please)?$",
            normalized,
        )
        if m_trail:
            had_wake_word = True
            normalized = m_trail.group(1).strip()

    normalized = re.sub(r"^(?:(?:hey|ok|okay|hi|yo|please)\s+)+", "", normalized)
    normalized = re.sub(r"(?:\s+(?:please|now))+$", "", normalized).strip()

    if normalized in _PAUSE_PHRASES:
        return "pause", had_wake_word
    if normalized in _RESUME_PHRASES:
        return "resume", had_wake_word
    if normalized in _STOP_PHRASES:
        return "stop", had_wake_word
    return None, had_wake_word


_PAUSE_PREFIX_CANDIDATES: tuple[str, ...] = tuple(
    sorted(_PAUSE_PHRASES, key=len, reverse=True)
)
_INLINE_PAUSE_BLOCKED_FIRST_WORDS = frozenset(
    {"for", "on", "until", "till", "to", "music", "video", "song", "audio", "playback"}
)


def split_execution_control_prefix(
    transcript: str,
    wake_word: str = "velan",
) -> tuple[Optional[ControlAction], bool, str]:
    """Parse exact control commands OR inline '<pause cue>, <new content>' utterances.

    Returns (action_or_None, had_wake_word, remaining_content).
    For example:
      - 'wait' -> ('pause', False, '')
      - 'wait, wrong movie, correct movie is Kalki' -> ('pause', False, 'wrong movie, correct movie is Kalki')
      - 'wait for the page to load' -> (None, False, '')
    """
    action, had_ww = classify_execution_control(transcript, wake_word=wake_word)
    if action is not None:
        return action, had_ww, ""

    raw = transcript.strip()
    if not raw:
        return None, False, ""

    ww_alt = _wake_word_alternation(wake_word)
    work = raw
    had_prefix_ww = False

    lead_ww = re.match(
        rf"^(?:(?:hey|ok|okay|hi|yo|please)\s+)*\b{ww_alt}\b[\s,:;.\-!?]+(.+)$",
        work,
        flags=re.IGNORECASE,
    )
    if lead_ww:
        had_prefix_ww = True
        work = lead_ww.group(1).strip()

    lead_greet = re.match(r"^(?:(?:hey|ok|okay|hi|yo|please)[\s,]+)+(.+)$", work, flags=re.IGNORECASE)
    if lead_greet:
        work = lead_greet.group(1).strip()

    for phrase in _PAUSE_PREFIX_CANDIDATES:
        match = re.match(
            rf"^{re.escape(phrase)}(?:\s+\b{ww_alt}\b)?(?P<sep>[\s,:;.\-!?]+)(?P<rest>.+)$",
            work,
            flags=re.IGNORECASE,
        )
        if not match:
            continue
        sep = match.group("sep")
        rest = match.group("rest").strip()
        if not rest:
            continue
        had_inline_ww = had_prefix_ww or bool(re.search(rf"\b{ww_alt}\b", match.group(0), flags=re.IGNORECASE))
        has_punct_sep = any(ch in sep for ch in (",", ":", ";", ".", "!", "?", "-"))
        rest_lower = rest.lower()
        first_word = re.split(r"[\s,!?.:;]+", rest_lower, maxsplit=1)[0]
        if not has_punct_sep:
            if first_word in _INLINE_PAUSE_BLOCKED_FIRST_WORDS:
                continue
            if re.match(r"^the\s+(?:music|video|song|audio|track|playback)\b", rest_lower):
                continue
        return "pause", had_inline_ww, rest

    return None, had_ww, ""


class ExecutionController:
    """Coordinates pause, resume, and stop signals across async graph loops and worker threads."""

    def __init__(
        self,
        on_pause: Optional[Callable[[], None]] = None,
        on_resume: Optional[Callable[[], None]] = None,
        on_stop: Optional[Callable[[], None]] = None,
    ) -> None:
        self._status: ExecutionStatus = "idle"
        self._async_resume_event = asyncio.Event()
        self._async_resume_event.set()
        self._thread_resume_event = threading.Event()
        self._thread_resume_event.set()
        self._cancel_event = threading.Event()
        self._active_task: Optional[asyncio.Task[Any]] = None
        self._steer_lock = threading.Lock()
        self._injected_messages: deque[str] = deque()
        self._async_steer_event = asyncio.Event()
        self._steer_generation = 0
        self._idle_queue: Optional[asyncio.Queue[Optional[str]]] = None
        self._idle_loop: Optional[asyncio.AbstractEventLoop] = None
        self._pending_idle_events: deque[str] = deque(maxlen=16)
        self._awaiting_confirmation = False
        self._timers: dict[str, dict[str, Any]] = {}
        self._timer_seq = 0
        self._on_pause = on_pause
        self._on_resume = on_resume
        self._on_stop = on_stop

    @property
    def status(self) -> ExecutionStatus:
        return self._status

    @property
    def is_active(self) -> bool:
        return self._status in ("running", "paused", "stopping")

    @property
    def is_running(self) -> bool:
        return self._status == "running"

    @property
    def is_paused(self) -> bool:
        return self._status == "paused"

    @property
    def is_stopping(self) -> bool:
        return self._status == "stopping" or self._cancel_event.is_set()

    @property
    def steer_generation(self) -> int:
        return self._steer_generation

    def inject_message(self, text: str) -> bool:
        """Queue a newly spoken user message directly into the running agent context."""
        cleaned = text.strip()
        if not cleaned or not self.is_active:
            return False
        with self._steer_lock:
            self._injected_messages.append(cleaned)
            self._steer_generation += 1
        self._async_steer_event.set()
        return True

    def has_injected_messages(self) -> bool:
        with self._steer_lock:
            return bool(self._injected_messages)

    def drain_injected_messages(self) -> list[str]:
        with self._steer_lock:
            items = list(self._injected_messages)
            self._injected_messages.clear()
        self._async_steer_event.clear()
        return items

    async def wait_for_steer(self) -> None:
        """Await until a live steering message is injected."""
        await self._async_steer_event.wait()

    def bind_idle_queue(
        self,
        queue: Optional[asyncio.Queue[Optional[str]]],
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> None:
        """Attach the main idle command queue so background events wake Velan when idle."""
        self._idle_queue = queue
        if loop is not None:
            self._idle_loop = loop
        else:
            try:
                self._idle_loop = asyncio.get_running_loop()
            except RuntimeError:
                self._idle_loop = None
        self.flush_pending_idle_events()

    def set_awaiting_confirmation(self, awaiting: bool) -> None:
        """Track whether confirmation prompt is active so events queue safely instead of being dropped."""
        self._awaiting_confirmation = bool(awaiting)

    def _enqueue_idle_payload(self, payload: str) -> bool:
        queue = self._idle_queue
        if queue is None:
            with self._steer_lock:
                self._pending_idle_events.append(payload)
            return False

        def _put() -> None:
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                with self._steer_lock:
                    self._pending_idle_events.append(payload)

        loop = self._idle_loop
        if loop is not None and not loop.is_closed():
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            if running_loop is loop:
                _put()
            else:
                loop.call_soon_threadsafe(_put)
            return True

        _put()
        return True

    def flush_pending_idle_events(self) -> int:
        """Forward any buffered idle background events onto the bound command queue."""
        if self._idle_queue is None:
            return 0
        flushed = 0
        while True:
            with self._steer_lock:
                if not self._pending_idle_events:
                    break
                payload = self._pending_idle_events.popleft()
            try:
                self._idle_queue.put_nowait(payload)
                flushed += 1
            except asyncio.QueueFull:
                with self._steer_lock:
                    self._pending_idle_events.appendleft(payload)
                break
        return flushed

    def drain_pending_idle_events(self) -> list[str]:
        """Drain buffered idle events when no asyncio queue is attached."""
        with self._steer_lock:
            items = list(self._pending_idle_events)
            self._pending_idle_events.clear()
        return items

    def inject_background_event(
        self,
        event_text: str,
        *,
        source: str = "system",
    ) -> bool:
        """Inject a proactive event into the running turn or wake the idle loop queue."""
        cleaned = event_text.strip()
        if not cleaned:
            return False

        if self.is_running and not self._awaiting_confirmation:
            return self.inject_message(f"[Background Event ({source})] {cleaned}")

        payload = format_proactive_event(cleaned, source=source)
        self._enqueue_idle_payload(payload)
        return True

    def schedule_timer(
        self,
        delay_seconds: float,
        label: str = "timer",
    ) -> tuple[str, str]:
        """Schedule an async background timer that injects an expiry event when done."""
        seconds = max(0.1, float(delay_seconds))
        clean_label = re.sub(r"\s+", " ", (label or "timer").strip()) or "timer"
        self._timer_seq += 1
        timer_id = f"timer-{self._timer_seq}"
        dur_text = _format_duration(seconds)

        async def _timer_worker() -> None:
            try:
                await asyncio.sleep(seconds)
                self._timers.pop(timer_id, None)
                self.inject_background_event(
                    f"Timer '{clean_label}' expired ({dur_text}).",
                    source="timer",
                )
            except asyncio.CancelledError:
                self._timers.pop(timer_id, None)
                raise

        task = asyncio.create_task(_timer_worker())
        self._timers[timer_id] = {
            "id": timer_id,
            "label": clean_label,
            "duration_s": seconds,
            "fire_at": time.monotonic() + seconds,
            "task": task,
        }
        return timer_id, dur_text

    def list_timers(self) -> list[dict[str, Any]]:
        """List currently active timers with remaining seconds."""
        now = time.monotonic()
        active: list[dict[str, Any]] = []
        for tid, info in list(self._timers.items()):
            task = info.get("task")
            if task is not None and task.done():
                self._timers.pop(tid, None)
                continue
            remaining = max(0.0, float(info["fire_at"]) - now)
            active.append(
                {
                    "id": tid,
                    "label": info["label"],
                    "remaining_s": remaining,
                }
            )
        return sorted(active, key=lambda item: item["remaining_s"])

    def cancel_timer(self, label_or_id: str = "") -> int:
        """Cancel matching active timers (or all timers if empty/'all')."""
        target = label_or_id.strip().lower()
        cancelled = 0
        for tid, info in list(self._timers.items()):
            label = str(info.get("label", "")).lower()
            if not target or target in {"all", "timers", tid.lower()} or target in label:
                task = info.get("task")
                self._timers.pop(tid, None)
                if task is not None and not task.done():
                    task.cancel()
                cancelled += 1
        return cancelled

    def cancel_all_timers(self) -> None:
        """Cancel every active background timer on shutdown."""
        self.cancel_timer("all")

    def begin(self, task: Optional[asyncio.Task[Any]] = None) -> None:
        """Mark an operation as running and clear prior pause/stop flags."""
        self._cancel_event.clear()
        self._async_resume_event.set()
        self._thread_resume_event.set()
        with self._steer_lock:
            self._injected_messages.clear()
        self._async_steer_event.clear()
        self._active_task = task
        self._status = "running"

    def set_task(self, task: Optional[asyncio.Task[Any]]) -> None:
        """Attach or update the asyncio Task owning the active operation."""
        self._active_task = task

    def finish(self) -> None:
        """Reset state back to idle after an operation finishes or stops."""
        self._cancel_event.clear()
        self._async_resume_event.set()
        self._thread_resume_event.set()
        self._awaiting_confirmation = False
        with self._steer_lock:
            self._injected_messages.clear()
        self._async_steer_event.clear()
        self._active_task = None
        self._status = "idle"
        self.flush_pending_idle_events()

    def pause(self) -> bool:
        """Pause an active running operation. Returns True if state changed to paused."""
        if self._status != "running":
            return False
        self._status = "paused"
        self._async_resume_event.clear()
        self._thread_resume_event.clear()
        if self._on_pause is not None:
            self._on_pause()
        return True

    def resume(self) -> bool:
        """Resume a paused operation. Returns True if state changed to running."""
        if self._status != "paused":
            return False
        self._status = "running"
        self._async_resume_event.set()
        self._thread_resume_event.set()
        if self._on_resume is not None:
            self._on_resume()
        return True

    def stop(self) -> bool:
        """Stop an active or paused operation immediately. Returns True if an operation was active."""
        if self._status == "idle":
            return False
        self._status = "stopping"
        self._cancel_event.set()
        # Unblock any waiters paused on resume events so they exit cleanly
        self._async_resume_event.set()
        self._thread_resume_event.set()
        if self._on_stop is not None:
            self._on_stop()
        if self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()
        return True

    async def checkpoint(self) -> None:
        """Suspend if paused, or raise OperationStoppedError if stopped."""
        if self._cancel_event.is_set():
            raise OperationStoppedError("Operation stopped by user.")
        while not self._async_resume_event.is_set():
            await self._async_resume_event.wait()
            if self._cancel_event.is_set():
                raise OperationStoppedError("Operation stopped by user.")
        if self._cancel_event.is_set():
            raise OperationStoppedError("Operation stopped by user.")

    def sync_checkpoint(self) -> None:
        """Blocking worker-thread checkpoint: wait while paused, raise if stopped."""
        if self._cancel_event.is_set():
            raise OperationStoppedError("Operation stopped by user.")
        while not self._thread_resume_event.is_set():
            self._thread_resume_event.wait(timeout=0.1)
            if self._cancel_event.is_set():
                raise OperationStoppedError("Operation stopped by user.")
        if self._cancel_event.is_set():
            raise OperationStoppedError("Operation stopped by user.")


_CURRENT_CONTROLLER: contextvars.ContextVar[Optional[ExecutionController]] = contextvars.ContextVar(
    "velan_exec_controller",
    default=None,
)


@contextmanager
def use_controller(controller: Optional[ExecutionController]) -> Iterator[None]:
    """Bind an ExecutionController to the current async/thread context."""
    token = _CURRENT_CONTROLLER.set(controller)
    try:
        yield
    finally:
        _CURRENT_CONTROLLER.reset(token)


def get_current_controller() -> Optional[ExecutionController]:
    """Return the active ExecutionController for the current context, if any."""
    return _CURRENT_CONTROLLER.get()


async def checkpoint_if_active() -> None:
    """Await pause/stop checkpoint if an ExecutionController is active in context."""
    ctrl = _CURRENT_CONTROLLER.get()
    if ctrl is not None:
        await ctrl.checkpoint()


def sync_checkpoint_if_active() -> None:
    """Check pause/stop from a worker thread if an ExecutionController is active in context."""
    ctrl = _CURRENT_CONTROLLER.get()
    if ctrl is not None:
        ctrl.sync_checkpoint()


_TIMER_SET_RE = re.compile(
    r"^(?:(?:please|hey|velan)\s+)*(?:set|start|create)\s+(?:a\s+)?timer\s+(?:for\s+)?(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)(?:\s+(?:for|named|called|labeled|to)\s+(?P<label>.+))?$",
    re.IGNORECASE,
)
_TIMER_INLINE_RE = re.compile(
    r"^(?:(?:please|hey|velan)\s+)*(?:set|start|create)\s+(?:a\s+)?(?P<num>\d+(?:\.\d+)?)[\s\-]*(?P<unit>s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)\s+timer(?:\s+(?:for|named|called|labeled|to)\s+(?P<label>.+))?$",
    re.IGNORECASE,
)
_REMIND_IN_RE = re.compile(
    r"^(?:(?:please|hey|velan)\s+)*remind\s+me\s+in\s+(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)\s+(?:to|about)\s+(?P<label>.+)$",
    re.IGNORECASE,
)
_TIMER_LIST_RE = re.compile(
    r"^(?:(?:please|hey|velan)\s+)*(?:list|show|check|what(?:'s| are))\s+(?:the\s+|my\s+|active\s+|running\s+)?timers?\??$",
    re.IGNORECASE,
)
_TIMER_CANCEL_RE = re.compile(
    r"^(?:(?:please|hey|velan)\s+)*(?:cancel|stop|clear|delete|remove)\s+(?:(?:the|my)\s+)?(?P<all>all\s+)?timers?(?:\s+(?:named|called|for)?\s*(?P<label>.+))?$",
    re.IGNORECASE,
)


def _unit_to_seconds(value: float, unit: str) -> float:
    u = unit.strip().lower()
    if u.startswith("h"):
        return value * 3600.0
    if u.startswith("m"):
        return value * 60.0
    return value


def parse_and_handle_timer_command(
    text: str,
    controller: ExecutionController,
) -> Optional[str]:
    """Handle deterministic timer commands (set/remind/list/cancel) with zero LLM latency."""
    cleaned = text.strip().rstrip(".!")
    if not cleaned:
        return None

    for pattern in (_TIMER_SET_RE, _TIMER_INLINE_RE, _REMIND_IN_RE):
        m = pattern.match(cleaned)
        if m:
            num = float(m.group("num"))
            seconds = _unit_to_seconds(num, m.group("unit"))
            label = (m.group("label") or "").strip() or "timer"
            if seconds <= 0:
                return "Please specify a positive duration for the timer."
            _, dur_text = controller.schedule_timer(seconds, label=label)
            if label == "timer":
                return f"Timer set for {dur_text}."
            return f"Timer '{label}' set for {dur_text}."

    if _TIMER_LIST_RE.match(cleaned):
        active = controller.list_timers()
        if not active:
            return "No active timers right now."
        parts = [f"{item['label']} ({_format_duration(item['remaining_s'])} left)" for item in active]
        return "Active timers: " + "; ".join(parts) + "."

    m_cancel = _TIMER_CANCEL_RE.match(cleaned)
    if m_cancel:
        target = "" if m_cancel.group("all") else (m_cancel.group("label") or "").strip()
        count = controller.cancel_timer(target)
        if count == 0:
            return "No matching active timers to cancel."
        return f"Cancelled {count} timer" + ("" if count == 1 else "s") + "."

    return None


class ProactiveEventMonitor:
    """Async background monitor feeding low-battery and finished-download events into ExecutionController."""

    def __init__(
        self,
        controller: ExecutionController,
        *,
        downloads_dir: Optional[Path] = None,
        battery_threshold: int = 15,
        poll_interval_s: float = 5.0,
        download_settle_s: float = 2.0,
        min_download_bytes: int = 10 * 1024 * 1024,
        min_download_age_s: float = 2.0,
        battery_fn: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.controller = controller
        self.downloads_dir = downloads_dir if downloads_dir is not None else (Path.home() / "Downloads")
        self.battery_threshold = int(battery_threshold)
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.download_settle_s = max(0.05, float(download_settle_s))
        self.min_download_bytes = int(min_download_bytes)
        self.min_download_age_s = float(min_download_age_s)
        self._battery_fn = battery_fn or psutil.sensors_battery

        self._low_battery_alerted = False
        self._seeded_files: set[str] = set()
        self._active_temp_downloads: dict[str, float] = {}
        self._tracked_downloads: dict[str, tuple[int, float, float]] = {}
        self._notified_files: set[str] = set()
        self._seed_downloads()

    def _seed_downloads(self) -> None:
        if not self.downloads_dir.exists() or not self.downloads_dir.is_dir():
            return
        now = time.monotonic()
        try:
            with os.scandir(self.downloads_dir) as entries:
                for entry in entries:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    ext = Path(entry.name).suffix.lower()
                    if ext in _TEMP_DOWNLOAD_EXTS:
                        stem = entry.name[: -len(ext)]
                        self._active_temp_downloads[stem] = now
                    else:
                        self._seeded_files.add(entry.name)
        except OSError:
            pass

    def check_battery_once(self) -> Optional[str]:
        """Poll battery status once and emit a one-shot alert if unplugged and < threshold."""
        try:
            battery = self._battery_fn()
        except Exception:
            return None
        if battery is None:
            return None

        percent = float(getattr(battery, "percent", 100.0))
        plugged = bool(getattr(battery, "power_plugged", False))

        if plugged or percent >= (self.battery_threshold + 5):
            self._low_battery_alerted = False
            return None

        if not plugged and percent < self.battery_threshold and not self._low_battery_alerted:
            self._low_battery_alerted = True
            msg = f"Battery is low ({int(round(percent))}%, unplugged). Please plug in your charger."
            self.controller.inject_background_event(msg, source="battery")
            return msg
        return None

    def check_downloads_once(self, now: Optional[float] = None) -> list[str]:
        """Check Downloads folder for completed long or browser temp-file downloads."""
        if not self.downloads_dir.exists() or not self.downloads_dir.is_dir():
            return []

        ts = time.monotonic() if now is None else float(now)
        current_temp_stems: dict[str, float] = {}
        current_files: dict[str, int] = {}

        try:
            with os.scandir(self.downloads_dir) as entries:
                for entry in entries:
                    try:
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        size = entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
                    ext = Path(entry.name).suffix.lower()
                    if ext in _TEMP_DOWNLOAD_EXTS:
                        stem = entry.name[: -len(ext)]
                        started_at = self._active_temp_downloads.get(stem, ts)
                        current_temp_stems[stem] = started_at
                    else:
                        current_files[entry.name] = size
        except OSError:
            return []

        emitted: list[str] = []

        # 1) Temp downloads (.crdownload / .part / .tmp ...) that vanished and produced final file
        for stem, started_at in list(self._active_temp_downloads.items()):
            if stem in current_temp_stems:
                continue
            final_size = current_files.get(stem)
            if final_size is not None and final_size > 0 and stem not in self._notified_files:
                elapsed = ts - started_at
                if final_size >= self.min_download_bytes or elapsed >= self.min_download_age_s:
                    msg = f"Download finished: {stem} ({_format_bytes_short(final_size)}) in Downloads."
                    self.controller.inject_background_event(msg, source="download")
                    self._notified_files.add(stem)
                    self._seeded_files.add(stem)
                    self._tracked_downloads.pop(stem, None)
                    emitted.append(msg)

        self._active_temp_downloads = current_temp_stems

        # 2) Direct large/long downloads appearing without temp extension that settle after growth
        for fname, size in current_files.items():
            if fname in self._seeded_files or fname in self._notified_files:
                continue
            if size <= 0:
                continue
            prev = self._tracked_downloads.get(fname)
            if prev is None:
                self._tracked_downloads[fname] = (size, ts, ts)
                continue
            prev_size, first_seen_ts, last_changed_ts = prev
            if size != prev_size:
                self._tracked_downloads[fname] = (size, first_seen_ts, ts)
                continue
            settled_for = ts - last_changed_ts
            total_age = ts - first_seen_ts
            if (
                settled_for >= self.download_settle_s
                and total_age >= self.min_download_age_s
                and size >= self.min_download_bytes
            ):
                msg = f"Download finished: {fname} ({_format_bytes_short(size)}) in Downloads."
                self.controller.inject_background_event(msg, source="download")
                self._notified_files.add(fname)
                self._seeded_files.add(fname)
                self._tracked_downloads.pop(fname, None)
                emitted.append(msg)

        for fname in list(self._tracked_downloads):
            if fname not in current_files:
                self._tracked_downloads.pop(fname, None)

        return emitted

    async def run(self, stop_event: asyncio.Event) -> None:
        """Continuously poll background events until stop_event is set."""
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.poll_interval_s)
                break
            except asyncio.TimeoutError:
                pass
            if stop_event.is_set():
                break
            self.check_battery_once()
            self.check_downloads_once()
