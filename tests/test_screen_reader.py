"""Tests for fast screen capture, UIA + WinRT OCR extraction, screen_click, and safety/routing."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import HumanMessage
from PIL import Image, ImageDraw, ImageFont

from velan.config import VelanSettings
from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore
from velan.tools.registry import build_all_tools, select_tools_for_messages
from velan.tools.safety import PermissionLevel, evaluate_tool_call
from velan.tools.screen_reader import (
    _clamp_monitor_region,
    _merge_tokens_into_lines,
    click_screen_element,
    extract_screen_content,
    get_cached_screen_element,
    group_ocr_results_into_lines,
    run_ocr_with_boxes_sync,
)


def test_group_ocr_results_into_lines_and_clamping() -> None:
    raw = [
        ([[120, 50], [210, 50], [210, 70], [120, 70]], "world", 0.95),
        ([[20, 52], [100, 52], [100, 72], [20, 72]], "Hello", 0.96),
        ([[20, 12], [180, 12], [180, 30], [20, 30]], "Header Line", 0.91),
        ([[20, 95], [120, 95], [120, 115], [20, 115]], "noise", 0.15),
    ]
    text = group_ocr_results_into_lines(raw, min_score=0.45)
    assert text == "Header Line\nHello world"

    virtual = {"left": 0, "top": 0, "width": 1920, "height": 1200}
    primary = {"left": 0, "top": 0, "width": 1920, "height": 1200}
    region, mode = _clamp_monitor_region((-7, -7, 1927, 1207), virtual, primary)
    assert mode == "active_window"
    assert region == {"left": 0, "top": 0, "width": 1920, "height": 1200}

    bad_region, bad_mode = _clamp_monitor_region((0, 0, 10, 10), virtual, primary)
    assert bad_mode == "full_screen"
    assert bad_region == primary

    # Column-gap splitting keeps sidebar files separate from editor text on the same Y row
    tokens = [
        (200.0, 50.0, 150.0, 190.0, 210.0, "README.md"),
        (200.0, 420.0, 720.0, 190.0, 210.0, "def main(): pass"),
    ]
    col_text, col_boxes = _merge_tokens_into_lines(tokens)
    assert "README.md  |  def main(): pass" in col_text
    assert col_boxes == [("README.md", 100, 200), ("def main(): pass", 570, 200)]


def test_real_winrt_ocr_fast_extraction_and_coordinates() -> None:
    img = Image.new("RGB", (1920, 1200), color=(30, 30, 30))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("consola.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    draw.text((80, 100), "SyntaxError: invalid syntax in main.py", fill=(240, 240, 240), font=font)
    draw.text((80, 220), "Lo-fi Coding Beats Video", fill=(240, 240, 240), font=font)

    t0 = time.perf_counter()
    extracted, boxes = run_ocr_with_boxes_sync(img, origin=(100, 50))
    elapsed_s = time.perf_counter() - t0

    assert elapsed_s < 2.0, f"WinRT OCR should be sub-second on CPU, took {elapsed_s:.2f}s"
    lower = extracted.lower()
    assert "syntaxerror" in lower or "syntax" in lower
    assert "coding beats" in lower
    assert any(abs(cx - 260) < 250 and abs(cy - 160) < 100 for _, cx, cy in boxes)


def test_screen_reader_uia_ocr_click_and_safety(tmp_path: Path, monkeypatch) -> None:
    settings = VelanSettings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs")

    all_tools = build_all_tools(
        settings,
        SQLiteMemoryStore(tmp_path / "m_sr.db"),
        SemanticMemoryStore(tmp_path / "c_sr", enabled=False),
    )

    for q in (
        "What videos are displaying on my youtube tab?",
        "What files are visible to me in vscode?",
        "What is the currently opened file?",
        "What icons can you see?",
        "What folders are opened?",
        "Open screen reader file.",
        "Open README.md in vscode",
        "What is this error on my screen?",
    ):
        selected = select_tools_for_messages([HumanMessage(content=q)], all_tools)
        names = {t.name for t in selected}
        assert "read_screen" in names
        assert "screen_click" in names
        assert "open_application" not in names
        assert "delete_to_recycle_bin" not in names

    # Render mock YouTube / VS Code window snapshot
    sample_img = Image.new("RGB", (1280, 720), color=(28, 28, 28))
    draw = ImageDraw.Draw(sample_img)
    try:
        font = ImageFont.truetype("segoeui.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
    draw.text((40, 80), "ValueError: port 8000 already in use", fill=(240, 240, 240), font=font)

    monkeypatch.setattr(
        "velan.tools.screen_reader.capture_screen_image_sync",
        lambda target="active_window": (sample_img, "YouTube - Google Chrome", target, (0, 0)),
    )
    monkeypatch.setattr(
        "velan.tools.screen_reader._collect_uia_elements_sync",
        lambda max_elements=38, time_budget_s=0.35: (
            "YouTube - Google Chrome",
            [
                ("button", "Minimize", 1800, 15),
                ("link", "Lo-fi Coding Beats", 420, 310),
                ("file", "config.py", 120, 220),
                ("file", "screen_reader.py", 120, 620),
                ("button", "Pay Now", 600, 500),
            ],
        ),
    )

    clicked: list[tuple[int, int, str, str, bool]] = []
    monkeypatch.setattr(
        "velan.tools.screen_reader._click_and_optional_type_sync",
        lambda x, y, action, win, type_text, press_enter: (
            clicked.append((x, y, action, type_text, press_enter)) or f"Performed {action} at ({x}, {y})"
        ),
    )

    out = asyncio.run(extract_screen_content(settings, target="active_window"))
    assert "Active Window: YouTube - Google Chrome" in out
    assert "Minimize" not in out
    assert "[1] link: Lo-fi Coding Beats" in out
    assert "[2] file: config.py" in out
    assert "[3] file: screen_reader.py" in out
    assert "valueerror" in out.lower() and "already in use" in out.lower()

    # Safety escalation for Pay Now element ID [4] (Minimize was filtered out)
    el_pay = get_cached_screen_element(4)
    assert el_pay is not None and el_pay.label == "Pay Now"
    pay_decision = evaluate_tool_call(
        "screen_click",
        {"element_id": 4, "action": "click"},
        settings,
        browser_element_label=el_pay.label,
    )
    assert pay_decision.level == PermissionLevel.DESTRUCTIVE
    assert pay_decision.requires_confirmation is True

    # Safe/moderate click by ID, fuzzy voice label ("screen reader file"), and ordinal ("first video")
    r1 = asyncio.run(click_screen_element(settings, element_id=1, action="click"))
    r2 = asyncio.run(
        click_screen_element(
            settings,
            label="screen reader file",
            action="click",
        )
    )
    r3 = asyncio.run(
        click_screen_element(
            settings,
            label="config.py",
            action="double_click",
            type_text="# hello\n",
            press_enter=False,
        )
    )
    assert "Lo-fi Coding Beats" in r1
    assert "screen_reader.py" in r2
    assert "config.py" in r3
    assert clicked == [
        (420, 310, "click", "", False),
        (120, 620, "click", "", False),
        (120, 220, "double_click", "# hello\n", False),
    ]

    # Mock vision mode test
    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"message": {"content": "Two video cards visible on YouTube."}}

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "_FakeClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, url: str, json: dict[str, Any]) -> _FakeResp:
            assert json["model"] == settings.ollama_model
            return _FakeResp()

    monkeypatch.setattr(httpx, "AsyncClient", _FakeClient)
    vis_out = asyncio.run(extract_screen_content(settings, target="active_window", use_vision=True))
    assert "Visual Summary:" in vis_out
    assert "Two video cards visible on YouTube." in vis_out


def test_vscode_structured_layout_report(tmp_path: Path, monkeypatch) -> None:
    settings = VelanSettings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs")
    vsc_img = Image.new("RGB", (1920, 1140), color=(30, 30, 30))
    d = ImageDraw.Draw(vsc_img)
    try:
        font = ImageFont.truetype("segoeui.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    d.text((280, 60), "apps_web.py", fill=(240, 240, 240), font=font)
    d.text((520, 60), "README.md", fill=(200, 200, 200), font=font)
    d.text((120, 160), "v tools", fill=(220, 220, 220), font=font)
    d.text((140, 210), "screen_reader.py", fill=(220, 220, 220), font=font)
    d.text((700, 210), "def extract_screen_content():", fill=(220, 220, 220), font=font)

    monkeypatch.setattr(
        "velan.tools.screen_reader.capture_screen_image_sync",
        lambda target="active_window": (vsc_img, "apps_web.py - Velan - Visual Studio Code", target, (0, 0)),
    )
    monkeypatch.setattr(
        "velan.tools.screen_reader._collect_uia_elements_sync",
        lambda max_elements=40, time_budget_s=0.32: (
            "apps_web.py - Velan - Visual Studio Code",
            [("button", "Explorer (Ctrl+Shift+E)", 24, 140)],
        ),
    )

    out = asyncio.run(extract_screen_content(settings, target="active_window"))
    assert "Currently Opened File: apps_web.py (Workspace: Velan)" in out
    assert "Open Tabs:" in out and "README.md" in out
    assert "Visible Files:" in out and "screen_reader.py" in out
    assert "Icons & Controls:" in out and "Explorer (Ctrl+Shift+E)" in out
