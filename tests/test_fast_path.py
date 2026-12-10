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


def test_youtube_same_tab_song_and_whatsapp_followup_fast_path(tmp_path: Path, monkeypatch) -> None:
    import webbrowser
    from velan.tools import apps_web, messaging
    from velan.tools.registry import build_tool_bundle

    apps_web._LAST_YOUTUBE_STATE["active"] = False
    apps_web._LAST_YOUTUBE_STATE["last_query"] = ""

    opened_urls: list[str] = []
    same_tab_urls: list[str] = []
    wa_calls: list[tuple[str, str, bool]] = []
    launched_apps: list[str] = []

    monkeypatch.setattr(webbrowser, "open", lambda u: opened_urls.append(u) or True)
    monkeypatch.setattr(apps_web, "_launch_app_sync", lambda name: launched_apps.append(name) or f"Opened {name}.")

    async def _fake_vid(q: str) -> str:
        slug = q.strip().lower().replace(" ", "_")
        return f"https://www.youtube.com/watch?v={slug}&autoplay=1"

    monkeypatch.setattr(apps_web, "_find_first_youtube_video_url", _fake_vid)

    rec_clicks: list[str] = []

    async def _fake_try_rec(query: str, _settings) -> str | None:
        if "recommended" in query.lower() or "believer" in query.lower():
            rec_clicks.append(query)
            return f"Clicked recommendation '{query}' in the current YouTube page."
        return None

    monkeypatch.setattr(apps_web, "_try_click_youtube_recommendation", _fake_try_rec)
    monkeypatch.setattr(
        apps_web,
        "_navigate_same_youtube_tab_sync",
        lambda u: same_tab_urls.append(u) or True,
    )

    def _fake_wa_sync(recipient: str, message: str, send: bool, resolved_phone=None, session_manager=None) -> str:
        wa_calls.append((recipient, message, send))
        return f"Drafted '{message}' for {recipient}."

    monkeypatch.setattr(messaging, "_send_whatsapp_sync", _fake_wa_sync)

    settings = VelanSettings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs")
    sqlite_store = SQLiteMemoryStore(tmp_path / "m3.db")
    sem = SemanticMemoryStore(tmp_path / "c3", enabled=False)
    bundle = build_tool_bundle(settings, sqlite_store, sem)
    tmap = {t.name: t for t in bundle.tools}
    wa_mgr = bundle.whatsapp_manager

    async def _run() -> None:
        # 1) Open YouTube and play first song -> opens via webbrowser.open
        r1 = await try_fast_path("Open YouTube and play Mira song", tmap, settings)
        assert r1 is not None and "Playing top YouTube result" in r1
        assert len(opened_urls) == 1 and "mira_song" in opened_urls[0]

        # 2) Ask to play another song matching recommendation -> clicks recommendation in same page
        r2 = await try_fast_path("play Believer", tmap, settings)
        assert r2 == "Clicked recommendation 'Believer' in the current YouTube page."
        assert rec_clicks == ["Believer"]

        # 3) Ask to play another song NOT in recommendations -> searches & plays in SAME tab
        r3 = await try_fast_path("play Kesariya song", tmap, settings)
        assert r3 is not None and "same YouTube tab" in r3
        assert len(same_tab_urls) == 1 and "kesariya" in same_tab_urls[0]
        assert len(opened_urls) == 1  # No second browser tab opened

        # 4) Search songs fast path -> stays in same tab
        r4 = await try_fast_path("search song Naatu Naatu", tmap, settings)
        assert r4 is not None and "same tab" in r4
        assert len(same_tab_urls) == 2 and "Naatu+Naatu" in same_tab_urls[1]

        # 5) Open WhatsApp to send message (no body yet) -> fast opens WhatsApp
        r_open_wa = await try_fast_path("open whatsapp to send message", tmap, settings, whatsapp_manager=wa_mgr)
        assert r_open_wa == "Opened whatsapp."
        assert launched_apps == ["whatsapp"]

        # 6) Open WhatsApp and send hello to Manasa -> drafts + sets pending confirm & remembers Manasa
        r_wa1 = await try_fast_path(
            "open whatsapp and send hello to Manasa",
            tmap,
            settings,
            whatsapp_manager=wa_mgr,
        )
        assert r_wa1 is not None and "Manasa" in r_wa1 and "Say 'yes'" in r_wa1
        assert wa_calls[-1] == ("Manasa", "hello", False)
        assert wa_mgr.last_recipient == "Manasa"

        # Confirm send via pending choice ('yes') -> sends with zero LLM
        kind, cand = wa_mgr.resolve_user_choice("yes")
        assert kind == "selected" and cand is not None
        r_confirm = await wa_mgr.complete_pending_choice(cand)
        assert "Manasa" in r_confirm
        assert wa_calls[-1] == ("Manasa", "hello", True)

        # 7) Ask to send another message without repeating name -> sends to same person (Manasa)
        r_wa2 = await try_fast_path(
            "send another message how are you",
            tmap,
            settings,
            whatsapp_manager=wa_mgr,
        )
        assert r_wa2 is not None and "Manasa" in r_wa2
        assert wa_calls[-1] == ("Manasa", "how are you", False)

        await sqlite_store.close()

    try:
        asyncio.run(_run())
    finally:
        apps_web._LAST_YOUTUBE_STATE["active"] = False
        apps_web._LAST_YOUTUBE_STATE["last_query"] = ""
