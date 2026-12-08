"""Execution control (pause, resume, stop) and voice/text control-command parsing."""

from __future__ import annotations

import asyncio
import contextvars
import re
import threading
from collections import deque
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Literal, Optional

from velan.audio.listener import _VELAN_PHONETIC_VARIANTS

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
        with self._steer_lock:
            self._injected_messages.clear()
        self._async_steer_event.clear()
        self._active_task = None
        self._status = "idle"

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
