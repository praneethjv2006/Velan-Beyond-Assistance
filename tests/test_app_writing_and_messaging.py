"""Tests for window-focused write_in_app, WhatsApp messaging safety, and tool routing."""

import asyncio
from pathlib import Path

from langchain_core.messages import HumanMessage

from velan.config import VelanSettings
from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore
from velan.tools.apps_web import APP_ALIASES
from velan.tools.messaging import _extract_phone_digits
from velan.tools.registry import build_all_tools, select_tools_for_messages
from velan.tools.safety import PermissionLevel, evaluate_tool_call


def test_app_aliases_and_phone_parsing() -> None:
    assert "whatsapp" in APP_ALIASES
    assert APP_ALIASES["whatsapp"] == ["whatsapp:"]
    assert _extract_phone_digits("+91 98765-43210") == "919876543210"
    assert _extract_phone_digits("Mom") is None
    assert _extract_phone_digits("12345") is None


def test_write_in_app_mocked(tmp_path: Path, monkeypatch) -> None:
    from velan.tools import desktop_control

    pasted: list[str] = []
    pressed: list[str] = []

    monkeypatch.setattr(desktop_control, "wait_and_focus_window_sync", lambda app, timeout_s=2.5: "Untitled - Notepad" if timeout_s > 1 else None)
    monkeypatch.setattr(desktop_control, "_launch_app_sync", lambda app, wait_focus=False: "Opened notepad.")
    monkeypatch.setattr(desktop_control, "_focus_editor_control_uia", lambda title: None)
    monkeypatch.setattr(desktop_control, "_paste_text_preserving_clipboard", lambda text: pasted.append(text))
    monkeypatch.setattr(desktop_control.pyautogui, "press", lambda key: pressed.append(key))

    settings = VelanSettings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs")
    tools = {
        t.name: t
        for t in build_all_tools(
            settings,
            SQLiteMemoryStore(tmp_path / "m.db"),
            SemanticMemoryStore(tmp_path / "c", enabled=False),
        )
    }

    res = asyncio.run(
        tools["write_in_app"].ainvoke(
            {"app_name": "notepad", "text": "Meeting notes:\n- Review Velan", "press_enter": True}
        )
    )
    assert "Untitled - Notepad" in res
    assert pasted == ["Meeting notes:\n- Review Velan"]
    assert pressed == ["enter"]


def test_write_in_app_reuses_open_notepad_and_appends_at_end(tmp_path: Path, monkeypatch) -> None:
    from velan.tools import desktop_control

    launched: list[str] = []
    pasted: list[str] = []
    hotkeys: list[tuple[str, ...]] = []

    monkeypatch.setattr(desktop_control, "wait_and_focus_window_sync", lambda app, timeout_s=2.5: "notes.txt - Notepad")
    monkeypatch.setattr(desktop_control, "_launch_app_sync", lambda app, wait_focus=False: launched.append(app) or "Opened")
    monkeypatch.setattr(desktop_control, "_focus_editor_control_uia", lambda title: None)
    monkeypatch.setattr(desktop_control, "_get_editor_trailing_info_uia", lambda title: (True, False))
    monkeypatch.setattr(desktop_control, "_paste_text_preserving_clipboard", lambda text: pasted.append(text))
    monkeypatch.setattr(desktop_control.pyautogui, "hotkey", lambda *keys: hotkeys.append(keys))
    monkeypatch.setattr(desktop_control.pyautogui, "press", lambda key: None)

    settings = VelanSettings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs")
    tools = {
        t.name: t
        for t in build_all_tools(
            settings,
            SQLiteMemoryStore(tmp_path / "m_append.db"),
            SemanticMemoryStore(tmp_path / "c_append", enabled=False),
        )
    }

    # Continue writing without new_document -> must NOT relaunch, jumps to Ctrl+End, prepends newline
    res_append = asyncio.run(
        tools["write_in_app"].ainvoke({"app_name": "notepad", "text": "Second line item"})
    )
    assert launched == []
    assert ("ctrl", "end") in hotkeys
    assert pasted == ["\nSecond line item"]
    assert "Appended" in res_append

    # Explicit new_document=True -> triggers Ctrl+N and writes cleanly without leading newline
    hotkeys.clear()
    pasted.clear()
    res_new = asyncio.run(
        tools["write_in_app"].ainvoke(
            {"app_name": "notepad", "text": "Fresh document", "new_document": True}
        )
    )
    assert launched == []
    assert ("ctrl", "n") in hotkeys
    assert ("ctrl", "end") not in hotkeys
    assert pasted == ["Fresh document"]
    assert "Wrote" in res_new


def test_compute_append_text_cases() -> None:
    from velan.tools.desktop_control import compute_append_text

    assert compute_append_text(False, False, "hello", continuing_existing=True) == "hello"
    assert compute_append_text(True, True, "hello", continuing_existing=True) == "hello"
    assert compute_append_text(True, False, "hello", continuing_existing=True) == "\nhello"
    assert compute_append_text(None, False, "hello", continuing_existing=True) == "\nhello"
    assert compute_append_text(True, False, "\nhello", continuing_existing=True) == "\nhello"
    assert compute_append_text(True, False, "hello", continuing_existing=False) == "hello"


def test_whatsapp_safety_gate_and_tool_routing(tmp_path: Path) -> None:
    settings = VelanSettings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs")

    draft_decision = evaluate_tool_call(
        "send_whatsapp_message",
        {"recipient": "Mom", "message": "I am on my way", "send": False},
        settings,
    )
    assert draft_decision.level == PermissionLevel.MODERATE
    assert draft_decision.requires_confirmation is False

    send_decision = evaluate_tool_call(
        "send_whatsapp_message",
        {"recipient": "Mom", "message": "I am on my way", "send": True},
        settings,
    )
    assert send_decision.level == PermissionLevel.DESTRUCTIVE
    assert send_decision.requires_confirmation is True
    assert "Mom" in send_decision.confirmation_prompt

    all_tools = build_all_tools(
        settings,
        SQLiteMemoryStore(tmp_path / "m2.db"),
        SemanticMemoryStore(tmp_path / "c2", enabled=False),
    )

    notepad_tools = {
        t.name
        for t in select_tools_for_messages(
            [HumanMessage(content="Open Notepad and write hello world")], all_tools
        )
    }
    assert {"open_application", "write_in_app", "keyboard_action"} <= notepad_tools

    wa_tools = {
        t.name
        for t in select_tools_for_messages(
            [HumanMessage(content="Open WhatsApp and send hello to Mom")], all_tools
        )
    }
    assert {"open_application", "send_whatsapp_message"} <= wa_tools


def test_whatsapp_saved_sqlite_contact_resolution(tmp_path: Path, monkeypatch) -> None:
    from velan.tools import messaging

    captured: list[tuple[str, str, bool, str | None]] = []

    def _fake_wa_sync(recipient: str, message: str, send: bool, resolved_phone: str | None = None) -> str:
        captured.append((recipient, message, send, resolved_phone))
        return f"Drafted for {recipient} via {resolved_phone}"

    monkeypatch.setattr(messaging, "_send_whatsapp_sync", _fake_wa_sync)

    settings = VelanSettings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs")
    sqlite_store = SQLiteMemoryStore(tmp_path / "contacts.db")
    tools = {
        t.name: t
        for t in build_all_tools(
            settings,
            sqlite_store,
            SemanticMemoryStore(tmp_path / "c3", enabled=False),
        )
    }

    async def _run() -> None:
        await sqlite_store.upsert_fact("mom_phone", "+91 98765 43210", category="contacts")
        res = await tools["send_whatsapp_message"].ainvoke(
            {"recipient": "Mom", "message": "Reached safely", "send": False}
        )
        assert "919876543210" in res
        await sqlite_store.close()

    asyncio.run(_run())
    assert captured == [("Mom", "Reached safely", False, "919876543210")]


def test_whatsapp_deep_uia_contact_scoring() -> None:
    from types import SimpleNamespace
    from velan.tools.messaging import _find_matching_contact_control

    class FakeRect:
        def __init__(self, left: int, top: int, right: int, bottom: int) -> None:
            self.left, self.top, self.right, self.bottom = left, top, right, bottom

        def width(self) -> int:
            return self.right - self.left

        def height(self) -> int:
            return self.bottom - self.top

    win_rect = FakeRect(0, 0, 1200, 800)
    search_box = SimpleNamespace(
        ControlTypeName="EditControl", Name="Mom", BoundingRectangle=FakeRect(20, 90, 300, 130)
    )
    right_pane_text = SimpleNamespace(
        ControlTypeName="TextControl", Name="Mom", BoundingRectangle=FakeRect(650, 200, 800, 230)
    )
    partial_match = SimpleNamespace(
        ControlTypeName="TextControl", Name="Moments group", BoundingRectangle=FakeRect(30, 220, 250, 240)
    )
    exact_row = SimpleNamespace(
        ControlTypeName="ListItemControl", Name="Mom", BoundingRectangle=FakeRect(20, 150, 340, 200)
    )

    nodes = [
        (15, search_box),
        (18, right_pane_text),
        (20, partial_match),
        (19, exact_row),
    ]
    picked = _find_matching_contact_control(nodes, win_rect, "Mom")
    assert picked is exact_row
