"""Integration tests for LangGraph agent, SQLite checkpoint persistence, confirmation gate, and live Ollama."""

import asyncio
from pathlib import Path
from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from velan.agent.graph import VelanAgent, select_recent_window
from velan.config import VelanSettings
from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore


class ScriptedToolChatModel(BaseChatModel):
    """Minimal deterministic chat model for testing LangGraph tool loops and interrupts."""

    responses: List[AIMessage]
    call_index: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-test"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedToolChatModel":
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        idx = min(self.call_index, len(self.responses) - 1)
        self.call_index += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[idx])])


def test_window_trimming_preserves_human_boundary() -> None:
    msgs = [
        HumanMessage(content="h1"),
        AIMessage(content="", tool_calls=[{"name": "get_volume", "args": {}, "id": "1", "type": "tool_call"}]),
        ToolMessage(content="50%", tool_call_id="1", name="get_volume"),
        AIMessage(content="Volume is 50 percent."),
        HumanMessage(content="h2"),
        AIMessage(content="Hi there."),
    ]
    trimmed = select_recent_window(msgs, max_messages=3)
    assert isinstance(trimmed[0], HumanMessage)
    assert trimmed[0].content == "h2"


def test_agent_multistep_checkpoint_and_confirmation(tmp_path: Path, monkeypatch) -> None:
    from velan.tools import files_system

    trashed: list[str] = []
    monkeypatch.setattr(files_system, "send2trash", lambda p: trashed.append(p))

    target_file = tmp_path / "draft.txt"
    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        checkpoint_db_path=tmp_path / "data" / "checkpoints.db",
        memory_db_path=tmp_path / "data" / "memory.db",
    )
    settings.ensure_directories()

    scripted = ScriptedToolChatModel(
        responses=[
            # Turn 1: create file
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_text_file",
                        "args": {"path": str(target_file), "content": "hello", "overwrite": False},
                        "id": "call_write_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="I created draft.txt for you."),
            # Turn 2: destructive delete -> triggers interrupt
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "delete_to_recycle_bin",
                        "args": {"path": str(target_file)},
                        "id": "call_del_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Cancelled deleting draft.txt."),
            # Turn 3: destructive delete again -> confirmed
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "delete_to_recycle_bin",
                        "args": {"path": str(target_file)},
                        "id": "call_del_2",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Moved draft.txt to the Recycle Bin."),
        ]
    )

    async def _run() -> None:
        sqlite_store = SQLiteMemoryStore(settings.memory_db_path)
        semantic_store = SemanticMemoryStore(settings.chroma_dir, enabled=False)
        agent = VelanAgent(settings, sqlite_store, semantic_store, llm=scripted)

        # Turn 1: non-destructive tool runs immediately
        reply1, pending1 = await agent.handle_user_input("Create draft.txt", thread_id="t1")
        assert pending1 is None
        assert "draft.txt" in reply1
        assert target_file.exists()

        # Turn 2: destructive tool pauses for confirmation, then user cancels
        prompt2, pending2 = await agent.handle_user_input("Delete draft.txt", thread_id="t1")
        assert pending2 is not None
        assert "Recycle Bin" in prompt2
        assert trashed == []

        reply2, pending2_after = await agent.resume_confirmation(False, thread_id="t1")
        assert pending2_after is None
        assert "Cancelled" in reply2
        assert trashed == []

        # Simulate restart: close agent and open a brand new instance pointing to same SQLite DB
        await agent.close()
        agent2 = VelanAgent(settings, SQLiteMemoryStore(settings.memory_db_path), semantic_store, llm=scripted)

        # Verify checkpoint state persisted across restart
        assert agent2._graph is None
        prompt3, pending3 = await agent2.handle_user_input("Delete draft.txt now", thread_id="t1")
        assert pending3 is not None
        reply3, pending3_after = await agent2.resume_confirmation("yes", thread_id="t1")
        assert pending3_after is None
        assert "Recycle Bin" in reply3
        assert len(trashed) == 1

        # Verify persisted history length on thread t1
        state = await agent2._graph.aget_state({"configurable": {"thread_id": "t1"}})
        assert len(state.values["messages"]) >= 6

        # Verify stream_user_input produces sentence chunks + sentinel
        q: asyncio.Queue = asyncio.Queue()
        reply_s, pending_s, streamed = await agent2.stream_user_input(
            "What time is it?",
            sentence_queue=q,
            thread_id="t1",
        )
        assert pending_s is None
        assert streamed is True
        items = []
        while not q.empty():
            items.append(q.get_nowait())
        assert items[-1] is None
        assert len(items) >= 2
        assert reply_s in items[0]
        await agent2.close()

    asyncio.run(_run())


def test_parallel_safe_tool_execution_and_order_preservation(tmp_path: Path, monkeypatch) -> None:
    import time
    from velan.tools import desktop_control, files_system

    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        checkpoint_db_path=tmp_path / "data" / "cp_par.db",
        memory_db_path=tmp_path / "data" / "mem_par.db",
        fast_path_enabled=False,
    )
    settings.ensure_directories()

    events: list[str] = []

    def _slow_sys_info() -> str:
        events.append("sys_start")
        time.sleep(0.22)
        events.append("sys_end")
        return "CPU 10%, RAM 40%"

    def _slow_list_windows() -> str:
        events.append("win_start")
        time.sleep(0.22)
        events.append("win_end")
        return "Open windows:\n- Visual Studio Code"

    def _seq_write_file(path: str, content: str, overwrite: bool, s: VelanSettings) -> str:
        events.append("write_run")
        return f"Wrote {len(content)} chars"

    monkeypatch.setattr(files_system, "_get_system_info_sync", _slow_sys_info)
    monkeypatch.setattr(desktop_control, "_list_windows_sync", _slow_list_windows)
    monkeypatch.setattr(files_system, "_write_text_file_sync", _seq_write_file)

    captured_tool_msgs: list[list[str]] = []

    class _CheckingModel(BaseChatModel):
        idx: int = 0

        @property
        def _llm_type(self) -> str:
            return "checking-par"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_CheckingModel":
            return self

        def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
            if self.idx == 0:
                self.idx += 1
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {"name": "get_system_info", "args": {}, "id": "p1", "type": "tool_call"},
                                    {"name": "list_windows", "args": {}, "id": "p2", "type": "tool_call"},
                                    {
                                        "name": "write_text_file",
                                        "args": {"path": str(tmp_path / "out.txt"), "content": "hi", "overwrite": False},
                                        "id": "p3",
                                        "type": "tool_call",
                                    },
                                ],
                            )
                        )
                    ]
                )
            tmsgs = [m.name for m in messages if isinstance(m, ToolMessage)]
            captured_tool_msgs.append(tmsgs)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="All checks complete."))])

    async def _run() -> None:
        agent = VelanAgent(
            settings,
            SQLiteMemoryStore(settings.memory_db_path),
            SemanticMemoryStore(settings.chroma_dir, enabled=False),
            llm=_CheckingModel(),
        )
        await agent.initialize()
        t0 = time.perf_counter()
        reply, pending = await agent.handle_user_input(
            "Check system info, list windows, and write a note",
            thread_id="t-par",
        )
        elapsed = time.perf_counter() - t0
        assert pending is None
        assert reply == "All checks complete."
        # Both 0.22s safe tools ran concurrently (<0.36s total tool time instead of >=0.44s sequential)
        assert elapsed < 0.40, f"Expected parallel speedup, took {elapsed:.2f}s"
        # Both parallel starts occurred before write_text_file ran
        assert events.index("write_run") > events.index("sys_end")
        assert events.index("write_run") > events.index("win_end")
        assert set(events[:2]) == {"sys_start", "win_start"}
        assert captured_tool_msgs[-1] == ["get_system_info", "list_windows", "write_text_file"]
        await agent.close()

    asyncio.run(_run())


def test_live_ollama_qwen_tool_calling_and_restart(tmp_path: Path) -> None:
    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        checkpoint_db_path=tmp_path / "data" / "checkpoints.db",
        memory_db_path=tmp_path / "data" / "memory.db",
    )
    settings.ensure_directories()

    async def _run() -> None:
        sqlite_store = SQLiteMemoryStore(settings.memory_db_path)
        semantic_store = SemanticMemoryStore(settings.chroma_dir, enabled=False)
        agent1 = VelanAgent(settings, sqlite_store, semantic_store)

        reply1, pending1 = await agent1.handle_user_input(
            "Check my system info and tell me my RAM usage briefly.",
            thread_id="live-t1",
        )
        assert pending1 is None
        assert len(reply1) > 5

        reply2, pending2 = await agent1.handle_user_input(
            "Remember that my name is Pranav.",
            thread_id="live-t1",
        )
        assert pending2 is None
        await agent1.close()

        # Restart agent and verify memory persists
        agent2 = VelanAgent(settings, SQLiteMemoryStore(settings.memory_db_path), semantic_store)
        reply3, pending3 = await agent2.handle_user_input(
            "What is my name?",
            thread_id="live-t1",
        )
        assert pending3 is None
        assert "pranav" in reply3.lower()
        await agent2.close()

    asyncio.run(_run())
