"""Thread-safe async pub/sub event bus connecting Velan's core loop to the Desktop HUD."""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Iterator, Optional


class UIEventBus:
    """Broadcasts live LLM thinking, tool actions, voice notices, responses, and control state to HUD clients."""

    def __init__(
        self,
        *,
        think_enabled: bool = True,
        wake_word_enabled: bool = True,
        input_mode: str = "both",
        tts_enabled: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._recent_feed: deque[dict[str, Any]] = deque(maxlen=120)
        self._history_seeded = False
        self._state: dict[str, Any] = {
            "status": "starting",
            "detail": "Initializing Velan subsystems...",
            "voice_notice": "",
            "voice_notice_kind": "info",
            "input_mode": input_mode,
            "tts_enabled": bool(tts_enabled),
            "think_enabled": bool(think_enabled),
            "mic_active": input_mode != "chat",
            "wake_word_enabled": bool(wake_word_enabled),
            "awaiting_confirm": False,
            "confirm_prompt": "",
        }
        self._control_handler: Optional[Any] = None

    def bind_loop(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        """Bind the asyncio event loop used to deliver UI updates safely from worker threads."""
        with self._lock:
            if loop is not None:
                self._loop = loop
            else:
                try:
                    self._loop = asyncio.get_running_loop()
                except RuntimeError:
                    self._loop = None

    def set_control_handler(self, handler: Any) -> None:
        """Register a callback accepting UI commands (start/pause/continue/stop/text/confirm/toggles)."""
        with self._lock:
            self._control_handler = handler

    def dispatch_command(self, payload: dict[str, Any]) -> None:
        """Forward a command sent from the HUD or tray icon to the registered backend loop handler."""
        with self._lock:
            handler = self._control_handler
            loop = self._loop
        if handler is None:
            return
        if loop is not None and not loop.is_closed():
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                handler(payload)
            else:
                loop.call_soon_threadsafe(handler, payload)
        else:
            handler(payload)

    def seed_history(self, turns: list[dict[str, Any]]) -> None:
        """Preload previous SQLite conversation turns so the HUD chat displays past inputs cleanly."""
        if not turns:
            return
        seeded: list[dict[str, Any]] = []
        with self._lock:
            if self._history_seeded:
                return
            self._history_seeded = True
            for turn in turns:
                role = str(turn.get("role", "")).strip().lower()
                content = str(turn.get("content", "")).strip()
                created_at = str(turn.get("created_at", ""))
                if not content:
                    continue
                if role == "user":
                    seeded.append(
                        {
                            "type": "user_message",
                            "text": content,
                            "input_mode": "history",
                            "created_at": created_at,
                            "history": True,
                            "ts": time.time(),
                        }
                    )
                elif role == "assistant":
                    seeded.append(
                        {
                            "type": "assistant_message",
                            "text": content,
                            "created_at": created_at,
                            "history": True,
                            "ts": time.time(),
                        }
                    )
            if not seeded:
                return
            existing = list(self._recent_feed)
            self._recent_feed.clear()
            for item in seeded:
                self._recent_feed.append(item)
            for item in existing:
                self._recent_feed.append(item)
        self.publish("history_loaded", turns=seeded)

    def get_snapshot(self) -> dict[str, Any]:
        """Return current HUD state and recent event feed for newly connected clients."""
        with self._lock:
            return {
                "type": "snapshot",
                "ts": time.time(),
                "state": dict(self._state),
                "feed": list(self._recent_feed),
            }

    def subscribe(self, maxsize: int = 256) -> asyncio.Queue[dict[str, Any]]:
        """Subscribe a WebSocket client queue to live HUD events."""
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=maxsize)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        """Remove a WebSocket client queue."""
        with self._lock:
            self._subscribers.discard(q)

    def update_state(self, **updates: Any) -> None:
        """Update canonical HUD state fields and emit a state event."""
        changed: dict[str, Any] = {}
        with self._lock:
            for k, v in updates.items():
                if self._state.get(k) != v:
                    self._state[k] = v
                    changed[k] = v
            snapshot_state = dict(self._state)
        if changed:
            self.publish("state", **snapshot_state)

    def publish_voice_notice(self, text: str, kind: str = "warn") -> None:
        """Update the live voice gate status notice (e.g., owner voice not detected) and notify HUD."""
        cleaned = text.strip()
        if not cleaned:
            return
        self.update_state(voice_notice=cleaned, voice_notice_kind=kind)
        self.publish("voice_notice", text=cleaned, kind=kind)

    @property
    def think_enabled(self) -> bool:
        with self._lock:
            return bool(self._state.get("think_enabled", True))

    def publish(self, event_type: str, **data: Any) -> None:
        """Publish an event to all connected HUD subscribers (thread-safe)."""
        event: dict[str, Any] = {
            "type": event_type,
            "ts": time.time(),
            **data,
        }
        if event_type in {
            "user_message",
            "assistant_message",
            "thinking_done",
            "action_start",
            "action_result",
            "proactive_event",
            "system_notice",
        }:
            with self._lock:
                self._recent_feed.append(event)

        with self._lock:
            subs = list(self._subscribers)
            loop = self._loop

        if not subs:
            return

        def _deliver() -> None:
            for q in subs:
                try:
                    q.put_nowait(event)
                except asyncio.QueueFull:
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                    try:
                        q.put_nowait(event)
                    except asyncio.QueueFull:
                        pass

        if loop is not None and not loop.is_closed():
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                _deliver()
            else:
                loop.call_soon_threadsafe(_deliver)
        else:
            _deliver()


_CURRENT_UI_BUS: contextvars.ContextVar[Optional[UIEventBus]] = contextvars.ContextVar(
    "velan_ui_bus",
    default=None,
)


@contextmanager
def use_ui_bus(bus: Optional[UIEventBus]) -> Iterator[None]:
    """Bind a UIEventBus to the active async/thread context."""
    token = _CURRENT_UI_BUS.set(bus)
    try:
        yield
    finally:
        _CURRENT_UI_BUS.reset(token)


def get_current_ui_bus() -> Optional[UIEventBus]:
    """Return the bound UIEventBus for the current context, if any."""
    return _CURRENT_UI_BUS.get()


def emit_ui_event(event_type: str, **data: Any) -> None:
    """Emit a UI event if a UIEventBus is active in context."""
    bus = _CURRENT_UI_BUS.get()
    if bus is not None:
        bus.publish(event_type, **data)
