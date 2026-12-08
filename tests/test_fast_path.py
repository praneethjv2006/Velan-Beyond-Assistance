"""Unit tests for deterministic zero-LLM fast-path router."""

import asyncio
from pathlib import Path

from velan.agent.fast_path import try_fast_path
from velan.config import VelanSettings
from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore
from velan.tools.registry import build_all_tools


def test_fast_path_safe_commands_and_fallthroughs(tmp_path: Path, monkeypatch) -> None:
    import webbrowser

    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda u: opened.append(u) or True)

    settings = VelanSettings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs")
    sqlite_store = SQLiteMemoryStore(tmp_path / "mem.db")
    sem = SemanticMemoryStore(tmp_path / "chroma", enabled=False)
    tool_map = {t.name: t for t in build_all_tools(settings, sqlite_store, sem)}

    async def _run() -> None:
        r_time = await try_fast_path("What time is it?", tool_map, settings)
        assert r_time is not None and r_time.startswith("It is ")

        r_web = await try_fast_path("open github", tool_map, settings)
        assert r_web is not None and "github.com" in r_web
        assert opened == ["https://github.com"]

        # Multi-clause must NOT be intercepted
        assert await try_fast_path("open github and check my RAM", tool_map, settings) is None
        # Destructive must NOT be intercepted
        assert await try_fast_path("close notepad", tool_map, settings) is None
        assert await try_fast_path("delete temp.txt", tool_map, settings) is None
        assert await try_fast_path("click Pay Now", tool_map, settings) is None
        # Conversational must NOT be intercepted
        assert await try_fast_path("Tell me a joke about Python", tool_map, settings) is None

        # Online knowledge queries must NOT trigger local find_path fast-path
        assert await try_fast_path("where is Paris", tool_map, settings) is None
        assert await try_fast_path("find out the weather", tool_map, settings) is None

        # Project/folder find & open fast-path
        folder_calls: list[dict] = []

        monkeypatch.setattr(
            "velan.tools.files_system.find_matching_paths_sync",
            lambda query, settings_arg, kind="any", **kwargs: [Path("D:/Projects")],
        )
        r_find = await try_fast_path("where is the Projects folder", tool_map, settings)
        assert r_find is not None and "Projects" in r_find

        monkeypatch.setattr(
            "velan.tools.files_system._open_local_path_sync",
            lambda q, s, app="default", kind="any", new_window=True: (
                folder_calls.append({"q": q, "app": app, "kind": kind, "new_window": new_window})
                or f"Opened {q} in {app}"
            ),
        )
        r_proj = await try_fast_path("open the Projects folder in a new vscode window", tool_map, settings)
        assert r_proj == "Opened projects in vscode"
        assert folder_calls == [{"q": "projects", "app": "vscode", "kind": "folder", "new_window": True}]

        # Screen/file click fast-path calls screen_click with zero LLM wait
        clicked_labels: list[dict] = []

        async def _fake_click_screen_element(settings_arg, **kwargs) -> str:
            clicked_labels.append(kwargs)
            return f"Clicked {kwargs.get('label')}"

        monkeypatch.setattr("velan.tools.screen_reader.click_screen_element", _fake_click_screen_element)
        r_sr = await try_fast_path("Open screen reader file.", tool_map, settings)
        assert r_sr == "Clicked screen reader file"
        r_md = await try_fast_path("Open README.md", tool_map, settings)
        assert r_md == "Clicked readme.md"
        assert len(clicked_labels) == 2

        await sqlite_store.close()

    asyncio.run(_run())


def test_select_tools_for_messages_reduces_context(tmp_path: Path) -> None:
    from langchain_core.messages import HumanMessage
    from velan.tools.registry import build_all_tools, select_tools_for_messages

    settings = VelanSettings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs")
    all_tools = build_all_tools(
        settings,
        SQLiteMemoryStore(tmp_path / "m2.db"),
        SemanticMemoryStore(tmp_path / "c2", enabled=False),
    )

    # Pure conversation binds 0 tools so prompt prefill stays <1s on CPU
    casual = select_tools_for_messages([HumanMessage(content="Explain what RAM is")], all_tools)
    assert casual == []

    # Memory save binds only memory tools
    mem_only = select_tools_for_messages([HumanMessage(content="Remember that my name is Pranav")], all_tools)
    assert {t.name for t in mem_only} == {"remember_fact", "recall_facts"}

    with_files = select_tools_for_messages([HumanMessage(content="Delete temp.txt on Desktop")], all_tools)
    names = {t.name for t in with_files}
    assert "delete_to_recycle_bin" in names
    assert "list_directory" in names
    assert "mouse_action" not in names
