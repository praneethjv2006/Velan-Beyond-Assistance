"""Unit and module tests for Velan automation, file, system, and memory tools."""

import asyncio
from pathlib import Path

from velan.config import VelanSettings
from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore
from velan.tools.registry import build_all_tools


def _tool_map(tmp_path: Path) -> dict:
    settings = VelanSettings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs")
    sqlite_store = SQLiteMemoryStore(tmp_path / "mem.db")
    semantic_store = SemanticMemoryStore(tmp_path / "chroma", enabled=False)
    tools = build_all_tools(settings, sqlite_store, semantic_store)
    return {t.name: t for t in tools}


def test_file_and_system_tools(tmp_path: Path) -> None:
    tools = _tool_map(tmp_path)

    async def _run() -> None:
        sys_info = await tools["get_system_info"].ainvoke({})
        assert "CPU usage:" in sys_info
        assert "RAM usage:" in sys_info

        folder = tmp_path / "workspace_test"
        res_mkdir = await tools["create_folder"].ainvoke({"path": str(folder)})
        assert "Folder ready" in res_mkdir
        assert folder.is_dir()

        note = folder / "hello.txt"
        res_write = await tools["write_text_file"].ainvoke(
            {"path": str(note), "content": "Velan local test", "overwrite": False}
        )
        assert "Wrote 16 characters" in res_write

        res_read = await tools["read_text_file"].ainvoke({"path": str(note)})
        assert res_read == "Velan local test"

        res_list = await tools["list_directory"].ainvoke({"path": str(folder)})
        assert "hello.txt" in res_list

        moved = folder / "renamed.txt"
        res_move = await tools["move_or_rename_path"].ainvoke(
            {"source": str(note), "destination": str(moved)}
        )
        assert "Moved" in res_move
        assert moved.exists()

        # Protected path should be blocked
        res_blocked = await tools["write_text_file"].ainvoke(
            {"path": r"C:\Windows\velan_should_fail.txt", "content": "x", "overwrite": True}
        )
        assert "Blocked" in res_blocked

    asyncio.run(_run())


def test_memory_tools(tmp_path: Path) -> None:
    tools = _tool_map(tmp_path)

    async def _run() -> None:
        res_save = await tools["remember_fact"].ainvoke(
            {"key": "preferred_editor", "value": "VS Code", "category": "tools"}
        )
        assert "Saved" in res_save

        res_recall = await tools["recall_facts"].ainvoke({"query": "editor"})
        assert "VS Code" in res_recall

        res_forget = await tools["forget_fact"].ainvoke({"key": "preferred_editor"})
        assert "Forgot" in res_forget

    asyncio.run(_run())


def test_volume_and_windows_readonly(tmp_path: Path) -> None:
    tools = _tool_map(tmp_path)

    async def _run() -> None:
        vol = await tools["get_volume"].ainvoke({})
        assert "System volume is" in vol

        wins = await tools["list_windows"].ainvoke({})
        assert "Open windows:" in wins or "No visible windows" in wins

    asyncio.run(_run())


def test_apps_and_web_tools_mocked(tmp_path: Path, monkeypatch) -> None:
    import webbrowser
    from velan.tools import apps_web

    opened_urls: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened_urls.append(url) or True)

    async def _fake_yt(query: str) -> str:
        return "https://www.youtube.com/watch?v=dQw4w9WgXcQ&autoplay=1"

    monkeypatch.setattr(apps_web, "_find_first_youtube_video_url", _fake_yt)

    tools = _tool_map(tmp_path)

    async def _run() -> None:
        r1 = await tools["open_website"].ainvoke({"url_or_name": "github"})
        assert "github.com" in r1
        r2 = await tools["search_google"].ainvoke({"query": "langgraph sqlite checkpointer"})
        assert "Searched Google" in r2
        r3 = await tools["search_youtube"].ainvoke({"query": "lofi beats", "play_first": True})
        assert "Playing top YouTube result" in r3

    asyncio.run(_run())
    assert len(opened_urls) == 3
    assert "google.com/search" in opened_urls[1]
    assert "watch?v=dQw4w9WgXcQ" in opened_urls[2]


def test_find_and_open_project_folder_in_new_vscode_window(tmp_path: Path, monkeypatch) -> None:
    import subprocess
    from langchain_core.messages import HumanMessage
    from velan.tools import files_system
    from velan.tools.registry import select_tools_for_messages
    from velan.tools.safety import PermissionLevel, evaluate_tool_call

    # Create mock Projects folder under tmp_path (skipping node_modules)
    projects_dir = tmp_path / "Projects"
    projects_dir.mkdir()
    (projects_dir / "README.md").write_text("# My Projects", encoding="utf-8")
    nm = tmp_path / "node_modules" / "Projects"
    nm.mkdir(parents=True)

    settings = VelanSettings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs")
    matches = files_system.find_matching_paths_sync(
        "Project",
        settings,
        kind="folder",
        search_roots=[tmp_path],
    )
    assert matches == [projects_dir.resolve()]

    # Verify routing & safety tiers
    assert evaluate_tool_call("find_path", {"query": "Projects"}, settings).level == PermissionLevel.SAFE
    assert evaluate_tool_call("open_local_path", {"query_or_path": "Projects", "app": "vscode"}, settings).level == PermissionLevel.MODERATE

    all_tools = list(_tool_map(tmp_path).values())
    routed = select_tools_for_messages(
        [HumanMessage(content="Open the Projects folder in a new VS Code window")],
        all_tools,
    )
    routed_names = {t.name for t in routed}
    assert {"find_path", "open_local_path"} <= routed_names
    assert "read_screen" not in routed_names
    assert "open_application" not in routed_names

    # Verify launching new VS Code window (-n) on the found Projects folder
    launched: list[list[str]] = []
    monkeypatch.setattr(files_system, "_get_search_roots", lambda _s: [tmp_path])
    monkeypatch.setattr(files_system, "_resolve_vscode_executable", lambda: r"C:\VSCode\Code.exe")
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda cmd, **kwargs: launched.append(list(cmd)) or object(),
    )

    tools = _tool_map(tmp_path)
    out = asyncio.run(
        tools["open_local_path"].ainvoke(
            {"query_or_path": "Projects", "app": "vscode", "kind": "folder", "new_window": True}
        )
    )
    assert "new VS Code window" in out
    assert str(projects_dir.resolve()) in out
    assert launched == [[r"C:\VSCode\Code.exe", "-n", str(projects_dir.resolve())]]


def test_read_file_smart_resolution_current_editor_and_summary_routing(tmp_path: Path, monkeypatch) -> None:
    import subprocess
    from langchain_core.messages import HumanMessage
    from velan.tools import files_system
    from velan.tools.registry import select_tools_for_messages

    proj = tmp_path / "DemoProj"
    sub = proj / "src"
    sub.mkdir(parents=True)
    mod_file = sub / "hello_mod.py"
    lines = [
        '"""Demo module that computes Fibonacci numbers and greets users."""',
        "from __future__ import annotations",
        "",
        "def helper_one(x: int) -> int:",
        "    return x + 1",
    ]
    for i in range(45):
        lines.append(f"# filler comment line {i} explaining internal logic in detail")
    lines.append("def summarize_target(name: str) -> str:")
    lines.append('    return f"Hello, {name}"')
    for i in range(25):
        lines.append(f"# trailing comment line {i}")
    lines.append("LAST_CONSTANT = 42")
    mod_file.write_text("\n".join(lines), encoding="utf-8")

    monkeypatch.setattr(files_system, "_get_search_roots", lambda _s: [tmp_path])
    monkeypatch.setattr(files_system, "_resolve_vscode_executable", lambda: r"C:\VSCode\Code.exe")
    opened_cmds: list[list[str]] = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: opened_cmds.append(list(cmd)) or object())

    tools = _tool_map(tmp_path)

    # 1) Bare filename search + large-file smart summary slice + optional open in VS Code (-r)
    res = asyncio.run(
        tools["read_text_file"].ainvoke(
            {"path": "hello_mod.py", "max_chars": 650, "open_in_app": "vscode"}
        )
    )
    assert f"File: {mod_file.resolve()}" in res
    assert "(opened in VS Code)" in res
    assert "Fibonacci" in res
    assert "def summarize_target" in res
    assert "LAST_CONSTANT = 42" in res
    assert opened_cmds == [[r"C:\VSCode\Code.exe", "-r", str(mod_file.resolve())]]

    # 2) 'current' resolves from active VS Code window title
    monkeypatch.setattr(files_system, "_active_editor_filename_hint", lambda: ("hello_mod.py", "DemoProj"))
    res_cur = asyncio.run(tools["read_text_file"].ainvoke({"path": "current", "max_chars": 520}))
    assert f"File: {mod_file.resolve()}" in res_cur
    assert "Fibonacci" in res_cur

    # 3) Tool routing for file summary questions stays lightweight and includes read_text_file
    all_tools = list(tools.values())
    q1 = {
        t.name
        for t in select_tools_for_messages(
            [HumanMessage(content="What is fast_path.py about?")],
            all_tools,
        )
    }
    assert {"read_text_file", "find_path"} <= q1
    assert "delete_to_recycle_bin" not in q1
    assert "open_application" not in q1

    q2 = {
        t.name
        for t in select_tools_for_messages(
            [HumanMessage(content="Open config.py and summarize it")],
            all_tools,
        )
    }
    assert {"read_text_file", "find_path", "open_local_path"} <= q2

    q3 = {
        t.name
        for t in select_tools_for_messages(
            [HumanMessage(content="What is this currently opened file about?")],
            all_tools,
        )
    }
    assert {"read_text_file", "read_screen"} <= q3


def test_persistent_path_cache_and_invalidation(tmp_path: Path, monkeypatch) -> None:
    import shutil
    from velan.tools import files_system

    proj_dir = tmp_path / "Projects" / "DemoApp"
    proj_dir.mkdir(parents=True)
    notes = proj_dir / "readme_notes.txt"
    notes.write_text("Hello persistent cache", encoding="utf-8")

    monkeypatch.setattr(files_system, "_get_search_roots", lambda _settings: [tmp_path])
    files_system._PATH_MATCH_CACHE.clear()

    real_find = files_system.find_matching_paths_sync
    scan_queries: list[str] = []

    def _counting_find(query, settings, kind="any", max_results=6, time_budget_s=1.6, search_roots=None):
        scan_queries.append(query)
        return real_find(
            query,
            settings,
            kind=kind,
            max_results=max_results,
            time_budget_s=time_budget_s,
            search_roots=search_roots,
        )

    monkeypatch.setattr(files_system, "find_matching_paths_sync", _counting_find)

    settings = VelanSettings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs")
    db_path = tmp_path / "mem.db"

    async def _run() -> None:
        sqlite1 = SQLiteMemoryStore(db_path)
        await sqlite1.initialize()
        sem1 = SemanticMemoryStore(tmp_path / "chroma", enabled=False)
        t1 = {t.name: t for t in build_all_tools(settings, sqlite1, sem1)}
        try:
            res_folder = await t1["find_path"].ainvoke({"query": "DemoApp", "kind": "folder"})
            assert str(proj_dir.resolve()) in res_folder
            assert len(scan_queries) == 1

            res_file = await t1["read_text_file"].ainvoke({"path": "readme_notes.txt"})
            assert "Hello persistent cache" in res_file
            assert len(scan_queries) == 2
        finally:
            await sqlite1.close()

        # Simulate process restart by clearing in-memory cache and opening a fresh store
        files_system._PATH_MATCH_CACHE.clear()
        sqlite2 = SQLiteMemoryStore(db_path)
        await sqlite2.initialize()
        sem2 = SemanticMemoryStore(tmp_path / "chroma", enabled=False)
        t2 = {t.name: t for t in build_all_tools(settings, sqlite2, sem2)}
        try:
            cached_folder = await t2["find_path"].ainvoke({"query": "demoapp", "kind": "folder"})
            assert str(proj_dir.resolve()) in cached_folder
            assert len(scan_queries) == 2

            cached_file = await t2["read_text_file"].ainvoke({"path": "readme_notes.txt"})
            assert "Hello persistent cache" in cached_file
            assert len(scan_queries) == 2

            # Moving the file must invalidate its cached path
            renamed = proj_dir / "renamed_notes.txt"
            move_res = await t2["move_or_rename_path"].ainvoke(
                {"source": str(notes), "destination": str(renamed)}
            )
            assert move_res.startswith("Moved ")
            assert await sqlite2.get_cached_path("readme_notes.txt", kind="file") is None

            # Deleting folder externally must auto-invalidate stale entry on next lookup
            shutil.rmtree(proj_dir)
            missing_res = await t2["find_path"].ainvoke({"query": "DemoApp", "kind": "folder"})
            assert "No folders or files found matching" in missing_res
            assert len(scan_queries) == 3
            assert await sqlite2.get_cached_path("DemoApp", kind="folder") is None
        finally:
            await sqlite2.close()

    asyncio.run(_run())
