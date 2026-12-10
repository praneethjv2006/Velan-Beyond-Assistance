"""Tests for user-trained multi-step fast-path routines backed by SQLite."""

from __future__ import annotations

import asyncio
import webbrowser
from pathlib import Path
from typing import Any, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from velan.agent.fast_path import try_fast_path
from velan.agent.graph import VelanAgent
from velan.config import VelanSettings
from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore
from velan.tools import apps_web, desktop_control, files_system
from velan.tools.registry import build_all_tools, select_tools_for_messages
from velan.tools.routine_tools import validate_routine_steps
from velan.tools.safety import PermissionLevel, evaluate_tool_call


class _CountingMultiStepLLM(BaseChatModel):
    responses: list[AIMessage]
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "counting-multistep"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_CountingMultiStepLLM":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        out = self.responses[min(self.call_count, len(self.responses) - 1)]
        self.call_count += 1
        return ChatResult(generations=[ChatGeneration(message=out)])


def test_sqlite_routines_crud_and_safety_validation(tmp_path: Path) -> None:
    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        memory_db_path=tmp_path / "data" / "mem.db",
    )
    settings.ensure_directories()
    sqlite_store = SQLiteMemoryStore(settings.memory_db_path)
    sem = SemanticMemoryStore(settings.chroma_dir, enabled=False)
    tools = {t.name: t for t in build_all_tools(settings, sqlite_store, sem)}

    async def _run() -> None:
        steps = [
            {"tool": "open_local_path", "args": {"query_or_path": "Projects", "app": "vscode", "kind": "folder", "new_window": True}},
            {"tool": "set_volume", "args": {"action": "set", "level": 30}},
            {"tool": "search_youtube", "args": {"query": "lofi beats", "play_first": True}},
        ]
        cleaned, err = validate_routine_steps(steps, tools, settings)
        assert err is None and len(cleaned) == 3

        # Reject destructive, blocked, unknown, or recursive steps
        _, err_dest = validate_routine_steps(
            [{"tool": "delete_to_recycle_bin", "args": {"path": "temp.txt"}}],
            tools,
            settings,
        )
        assert err_dest is not None and "confirmation" in err_dest

        _, err_blk = validate_routine_steps(
            [{"tool": "write_text_file", "args": {"path": r"C:\Windows\bad.txt", "content": "x"}}],
            tools,
            settings,
        )
        assert err_blk is not None and "blocked" in err_blk

        _, err_rec = validate_routine_steps(
            [{"tool": "save_routine", "args": {"trigger": "x", "steps": []}}],
            tools,
            settings,
        )
        assert err_rec is not None

        assert evaluate_tool_call("save_routine", {"trigger": "study mode", "steps": steps}, settings).level == PermissionLevel.MODERATE
        assert evaluate_tool_call("list_routines", {}, settings).level == PermissionLevel.SAFE
        assert evaluate_tool_call("delete_routine", {"trigger": "study mode"}, settings).level == PermissionLevel.DESTRUCTIVE

        await sqlite_store.upsert_routine("Study Mode!", cleaned)
        matched = await sqlite_store.find_matching_routine("start study mode")
        assert matched is not None
        assert matched["trigger"] == "study mode"
        assert len(matched["steps"]) == 3

        await sqlite_store.increment_routine_use("study mode")
        listed = await sqlite_store.list_routines()
        assert len(listed) == 1 and listed[0]["use_count"] == 1

        assert await sqlite_store.delete_routine("study mode") is True
        assert await sqlite_store.find_matching_routine("study mode") is None
        await sqlite_store.close()

    asyncio.run(_run())


def test_user_trained_multistep_routine_save_and_zero_llm_replay(tmp_path: Path, monkeypatch) -> None:
    events: list[str] = []
    monkeypatch.setattr(
        files_system,
        "_open_local_path_sync",
        lambda q, s, app="default", kind="any", new_window=True: (
            events.append(f"open:{q}:{app}:{new_window}") or f"Opened {q} in VS Code."
        ),
    )
    monkeypatch.setattr(
        desktop_control,
        "_set_volume_sync",
        lambda action, level: events.append(f"vol:{action}:{level}") or f"Volume set to {level}%.",
    )

    async def _fake_yt(q: str) -> str:
        return "https://www.youtube.com/watch?v=dQw4w9WgXcQ&autoplay=1"

    monkeypatch.setattr(apps_web, "_find_first_youtube_video_url", _fake_yt)
    monkeypatch.setattr(webbrowser, "open", lambda url: events.append(f"yt:{url}") or True)

    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        checkpoint_db_path=tmp_path / "data" / "cp_r.db",
        memory_db_path=tmp_path / "data" / "mem_r.db",
    )
    settings.ensure_directories()

    llm1 = _CountingMultiStepLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "open_local_path",
                        "args": {"query_or_path": "Projects", "app": "vscode", "kind": "folder", "new_window": True},
                        "id": "tc1",
                        "type": "tool_call",
                    },
                    {
                        "name": "set_volume",
                        "args": {"action": "set", "level": 30},
                        "id": "tc2",
                        "type": "tool_call",
                    },
                    {
                        "name": "search_youtube",
                        "args": {"query": "lofi beats", "play_first": True},
                        "id": "tc3",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="Opened Projects in VS Code, set volume to 30 percent, and started lofi beats."),
        ]
    )

    async def _run() -> None:
        store1 = SQLiteMemoryStore(settings.memory_db_path)
        sem1 = SemanticMemoryStore(settings.chroma_dir, enabled=False)
        agent1 = VelanAgent(settings, store1, sem1, llm=llm1)
        await agent1.initialize()

        # Turn 1: Run multi-step workflow via LLM
        reply1, pending1 = await agent1.handle_user_input(
            "Open Projects folder in a new VS Code window, set volume to 30, and play lofi beats on YouTube",
            thread_id="t-routine",
        )
        assert pending1 is None
        assert llm1.call_count == 2
        assert len(events) == 3

        # Turn 2: Save last successful multi-step turn as 'study mode' (0 LLM calls!)
        reply2, pending2 = await agent1.handle_user_input("Save that as study mode", thread_id="t-routine")
        assert pending2 is None
        assert llm1.call_count == 2  # Zero LLM calls used to save!
        assert "Saved routine 'study mode'" in reply2
        assert "3 steps" in reply2

        # Check fast-path 'list routines'
        list_reply = await try_fast_path(
            "list routines",
            agent1.tool_map,
            settings,
            sqlite_store=store1,
        )
        assert list_reply is not None and "study mode" in list_reply
        await agent1.close()

        # Turn 3: Simulate brand-new session/restart with fresh VelanAgent -> 0 LLM calls on replay!
        events.clear()
        llm2 = _CountingMultiStepLLM(responses=[AIMessage(content="Should not be called!")])
        store2 = SQLiteMemoryStore(settings.memory_db_path)
        sem2 = SemanticMemoryStore(settings.chroma_dir, enabled=False)
        agent2 = VelanAgent(settings, store2, sem2, llm=llm2)
        await agent2.initialize()

        q: asyncio.Queue[Optional[str]] = asyncio.Queue()
        reply3, pending3, streamed = await agent2.stream_user_input(
            "start study mode",
            sentence_queue=q,
            thread_id="t-routine-new",
        )
        assert pending3 is None
        assert streamed is True
        assert llm2.call_count == 0  # Zero LLM calls!
        assert events == [
            "open:Projects:vscode:True",
            "vol:set:30",
            "yt:https://www.youtube.com/watch?v=dQw4w9WgXcQ&autoplay=1",
        ]
        assert "Opened Projects in VS Code." in reply3
        assert "Volume set to 30%." in reply3

        # Direct routine teaching routing check
        routed = {
            t.name
            for t in select_tools_for_messages(
                [HumanMessage(content="Create a routine called coding setup")],
                agent2.tools,
            )
        }
        assert {"save_routine", "list_routines"} <= routed
        assert "delete_routine" not in routed

        await agent2.close()

    asyncio.run(_run())
