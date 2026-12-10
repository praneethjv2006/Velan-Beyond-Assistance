"""Tests for Velan Desktop HUD server, live thinking/action streaming, icon, and voice/click sync."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import httpx
import websockets
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from velan.agent.graph import VelanAgent
from velan.config import VelanSettings
from velan.main import parse_args, run_voice_loop
from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore
from velan.ui.desktop_app import (
    APP_USER_MODEL_ID,
    activate_existing_hud,
    create_windows_shortcut,
    ensure_velan_icon,
    pick_available_port,
)
from velan.ui.events import UIEventBus, emit_ui_event, use_ui_bus
from velan.ui.server import HUDServer


def test_ui_event_bus_and_icon_and_args(tmp_path: Path) -> None:
    args = parse_args(["--ui", "--no-wake-word"])
    assert args.mode == "ui"
    assert args.no_wake_word is True

    ico_path, img = ensure_velan_icon(tmp_path / "velan.ico")
    assert ico_path.exists()
    assert ico_path.stat().st_size > 1000
    assert img.size == (256, 256)

    # Verify Windows .lnk shortcut carries matching System.AppUserModel.ID
    from win32com.propsys import propsys, pscon

    lnk = create_windows_shortcut(
        tmp_path / "Velan AI.lnk",
        target_exe=Path(r"C:\Python312\pythonw.exe"),
        arguments=r'"D:\Velan\launch_velan_hud.pyw"',
        working_dir=Path(r"D:\Velan"),
        icon_path=ico_path,
    )
    assert lnk.exists()
    store = propsys.SHGetPropertyStoreFromParsingName(str(lnk))
    assert store.GetValue(pscon.PKEY_AppUserModel_ID).GetValue() == APP_USER_MODEL_ID

    async def _run() -> None:
        bus = UIEventBus(think_enabled=True, wake_word_enabled=True)
        bus.bind_loop()
        q = bus.subscribe()

        received_cmds: list[dict[str, Any]] = []
        bus.set_control_handler(lambda cmd: received_cmds.append(cmd))
        bus.dispatch_command({"type": "control", "action": "pause"})
        assert received_cmds == [{"type": "control", "action": "pause"}]

        bus.update_state(status="thinking", detail="Reasoning...")
        with use_ui_bus(bus):
            emit_ui_event("thinking_delta", delta="Step 1. ")
        bus.publish("assistant_message", text="Done.")

        evs = [q.get_nowait(), q.get_nowait(), q.get_nowait()]
        assert [e["type"] for e in evs] == ["state", "thinking_delta", "assistant_message"]
        snap = bus.get_snapshot()
        assert snap["state"]["status"] == "thinking"
        assert any(item["type"] == "assistant_message" for item in snap["feed"])
        bus.unsubscribe(q)

    asyncio.run(_run())


def test_hud_server_http_and_websocket(tmp_path: Path) -> None:
    async def _run() -> None:
        bus = UIEventBus(think_enabled=True, wake_word_enabled=True)
        bus.bind_loop()
        dispatched: list[dict[str, Any]] = []
        activated = 0
        bus.set_control_handler(lambda p: dispatched.append(p))

        def _on_act() -> None:
            nonlocal activated
            activated += 1

        port = pick_available_port("127.0.0.1", 18765)
        server = HUDServer(bus, host="127.0.0.1", port=port, on_activate=_on_act)
        await server.start()
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r_idx = await client.get(server.url)
                assert r_idx.status_code == 200
                assert "VELAN // Autonomous Neural HUD" in r_idx.text
                assert "status-ribbon" not in r_idx.text
                # Calendar is positioned after Local Storage Nodes and before Voice Security Gate
                pos_storage = r_idx.text.index("LOCAL STORAGE NODES")
                pos_cal = r_idx.text.index("NEURAL CALENDAR")
                pos_gate = r_idx.text.index("VOICE SECURITY GATE")
                assert pos_storage < pos_cal < pos_gate
                assert "calModalBackdrop" in r_idx.text
                assert "SAVE EVENT" in r_idx.text
                pos_reactor = r_idx.text.index('id="reactorScene"')
                pos_subtitle = r_idx.text.index('id="subtitleCaption"')
                pos_ctrl = r_idx.text.index('id="btnStart"')
                assert pos_reactor < pos_subtitle < pos_ctrl
                assert 'class="subtitle-stage"' not in r_idx.text
                assert 'id="modeBothBtn"' not in r_idx.text
                pos_voice = r_idx.text.index('id="btnVoiceToggle"')
                pos_wake = r_idx.text.index('id="btnWakeToggle"')
                assert pos_voice < pos_wake
                pos_stream_close = r_idx.text.index("</section>", r_idx.text.index('class="stream-pane hud-card"'))
                pos_cmd = r_idx.text.index('id="commandForm"')
                assert pos_stream_close < pos_cmd
                r_ico = await client.get(f"http://127.0.0.1:{port}/favicon.ico")
                assert r_ico.status_code == 200
                assert len(r_ico.content) > 1000
                r_health = await client.get(f"http://127.0.0.1:{port}/api/health")
                assert r_health.status_code == 200
                assert r_health.json()["ok"] is True
                assert r_health.json()["app"] == "velan-hud"

            assert await asyncio.to_thread(activate_existing_hud, "127.0.0.1", port) is True
            assert activated == 1

            async with websockets.connect(f"ws://127.0.0.1:{port}/ws") as ws:
                first = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                assert first["type"] == "snapshot"
                second = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                assert second["type"] == "telemetry"

                bus.publish("thinking_delta", delta="Checking telemetry...")
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                assert ev["type"] == "thinking_delta"
                assert ev["delta"] == "Checking telemetry..."

                await ws.send(json.dumps({"type": "control", "action": "stop"}))
                await asyncio.sleep(0.05)
                assert dispatched == [{"type": "control", "action": "stop"}]
        finally:
            await server.stop()

    asyncio.run(_run())


def test_hud_calendar_sqlite_persistence_and_crud(tmp_path: Path) -> None:
    db_path = tmp_path / "cal_mem.db"

    async def _run() -> None:
        bus = UIEventBus()
        bus.bind_loop()
        store1 = SQLiteMemoryStore(db_path)
        await store1.initialize()
        port = pick_available_port("127.0.0.1", 18775)
        server1 = HUDServer(bus, host="127.0.0.1", port=port, sqlite_store=store1)
        await server1.start()
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r_add = await client.post(
                    f"http://127.0.0.1:{port}/api/calendar",
                    json={
                        "event_date": "2026-12-10",
                        "title": "Team Sync",
                        "event_time": "17:30",
                        "notes": "Review HUD layout",
                    },
                )
                assert r_add.status_code == 200
                created = r_add.json()["event"]
                assert created["title"] == "Team Sync"
                eid = created["id"]

                r_edit = await client.put(
                    f"http://127.0.0.1:{port}/api/calendar/{eid}",
                    json={
                        "event_date": "2026-12-10",
                        "title": "Team Sync Updated",
                        "event_time": "18:00",
                        "notes": "Updated notes",
                    },
                )
                assert r_edit.status_code == 200
                assert r_edit.json()["event"]["title"] == "Team Sync Updated"
        finally:
            await server1.stop()
            await store1.close()

        # Simulate restart with fresh SQLiteMemoryStore + HUDServer
        store2 = SQLiteMemoryStore(db_path)
        await store2.initialize()
        port2 = pick_available_port("127.0.0.1", 18776)
        server2 = HUDServer(bus, host="127.0.0.1", port=port2, sqlite_store=store2)
        await server2.start()
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r_list = await client.get(f"http://127.0.0.1:{port2}/api/calendar?month=2026-12")
                assert r_list.status_code == 200
                evts = r_list.json()["events"]
                assert len(evts) == 1
                assert evts[0]["title"] == "Team Sync Updated"
                assert evts[0]["event_time"] == "18:00"

                r_del = await client.delete(f"http://127.0.0.1:{port2}/api/calendar/{evts[0]['id']}")
                assert r_del.status_code == 200 and r_del.json()["deleted"] is True

                r_empty = await client.get(f"http://127.0.0.1:{port2}/api/calendar?month=2026-12")
                assert r_empty.json()["events"] == []
        finally:
            await server2.stop()
            await store2.close()

    asyncio.run(_run())


class _ReasoningStreamingModel(BaseChatModel):
    step: int = 0

    @property
    def _llm_type(self) -> str:
        return "reasoning-streaming-test"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_ReasoningStreamingModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Fallback"))])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        idx = self.step
        self.step += 1
        if idx == 0:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    additional_kwargs={"reasoning_content": "Need to inspect volume first. "},
                )
            )
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[{"name": "get_volume", "args": "{}", "id": "tc_v1", "index": 0}],
                )
            )
        else:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    additional_kwargs={"reasoning_content": "Volume retrieved cleanly."},
                )
            )
            yield ChatGenerationChunk(message=AIMessageChunk(content="Current system volume is checked. "))
            yield ChatGenerationChunk(message=AIMessageChunk(content="All set."))


def test_agent_streams_thinking_actions_and_answer_to_ui_bus(tmp_path: Path) -> None:
    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        checkpoint_db_path=tmp_path / "data" / "checkpoints.db",
        memory_db_path=tmp_path / "data" / "memory.db",
        fast_path_enabled=False,
    )
    settings.ensure_directories()

    async def _run() -> None:
        sqlite_store = SQLiteMemoryStore(settings.memory_db_path)
        sem = SemanticMemoryStore(settings.chroma_dir, enabled=False)
        agent = VelanAgent(settings, sqlite_store, sem, llm=_ReasoningStreamingModel())
        await agent.initialize()

        bus = UIEventBus()
        bus.bind_loop()
        q_ui = bus.subscribe()
        q_tts: asyncio.Queue[Optional[str]] = asyncio.Queue()

        with use_ui_bus(bus):
            reply, pending, _ = await agent.stream_user_input(
                "Check my volume",
                sentence_queue=q_tts,
                thread_id="t-hud-think",
            )

        assert pending is None
        assert "All set." in reply

        # TTS queue must receive only spoken answer sentences, NEVER reasoning tokens
        spoken: list[str] = []
        while not q_tts.empty():
            item = q_tts.get_nowait()
            if item is not None:
                spoken.append(item)
        spoken_joined = " ".join(spoken)
        assert "Current system volume is checked." in spoken_joined
        assert "Need to inspect volume first" not in spoken_joined

        # UI queue must contain thinking, action_start/result, answer_delta, and final assistant_message
        ui_events: list[dict[str, Any]] = []
        while not q_ui.empty():
            ui_events.append(q_ui.get_nowait())
        types = [e["type"] for e in ui_events]
        assert "thinking_delta" in types
        assert "thinking_done" in types
        assert "action_start" in types
        assert "action_result" in types
        assert "answer_delta" in types
        assert "assistant_message" in types
        bus.unsubscribe(q_ui)
        await agent.close()

    asyncio.run(_run())


def test_voice_loop_ui_buttons_and_voice_control_stay_synced(tmp_path: Path) -> None:
    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        wake_word="velan",
        wake_word_enabled=True,
    )

    class _FakeListener:
        def __init__(self, script: asyncio.Queue[Optional[bytes]]) -> None:
            self.script = script
            self.paused = False

        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def set_paused(self, paused: bool) -> None:
            self.paused = paused

        async def listen_utterance(self, timeout: float | None = None) -> bytes | None:
            try:
                return await asyncio.wait_for(self.script.get(), timeout=timeout or 0.05)
            except asyncio.TimeoutError:
                return None

    class _FakeSTT:
        async def transcribe_wav_bytes(self, wav_bytes: bytes) -> str:
            return wav_bytes.decode("utf-8")

    class _FakeAgent:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.calls: list[str] = []

        async def stream_user_input(
            self,
            text: str,
            sentence_queue: asyncio.Queue[Optional[str]],
            thread_id: Optional[str] = None,
        ) -> tuple[str, Optional[dict], bool]:
            from velan.agent.execution import checkpoint_if_active

            self.calls.append(text)
            self.started.set()
            for _ in range(10):
                await asyncio.sleep(0.02)
                await checkpoint_if_active()
            emit_ui_event("assistant_message", text=f"Processed: {text}")
            await sentence_queue.put(f"Processed: {text}")
            await sentence_queue.put(None)
            return f"Processed: {text}", None, True

        async def cleanup_stopped_turn(self, thread_id: Optional[str] = None) -> None:
            pass

    async def _run() -> None:
        bus = UIEventBus(think_enabled=True, wake_word_enabled=True)
        q_ui = bus.subscribe()
        utterances: asyncio.Queue[Optional[bytes]] = asyncio.Queue()
        listener = _FakeListener(utterances)
        agent = _FakeAgent()
        ext_exit = asyncio.Event()

        async def _driver() -> None:
            await asyncio.sleep(0.08)
            # Click Pause while idle -> mic goes standby
            bus.dispatch_command({"type": "control", "action": "pause"})
            await asyncio.sleep(0.05)
            assert listener.paused is True
            assert bus.get_snapshot()["state"]["mic_active"] is False

            # Click Start -> mic live again
            bus.dispatch_command({"type": "control", "action": "start"})
            await asyncio.sleep(0.05)
            assert listener.paused is False
            assert bus.get_snapshot()["state"]["mic_active"] is True

            # Submit text from HUD -> pause via click -> continue via click
            bus.dispatch_command({"type": "submit_text", "text": "check status"})
            await agent.started.wait()
            bus.dispatch_command({"type": "control", "action": "pause"})
            await asyncio.sleep(0.06)
            assert bus.get_snapshot()["state"]["status"] == "paused"

            bus.dispatch_command({"type": "control", "action": "continue"})
            await asyncio.sleep(0.25)
            assert agent.calls == ["check status"]

            # Toggle Think mode
            bus.dispatch_command({"type": "toggle_think", "enabled": False})
            await asyncio.sleep(0.03)
            assert bus.think_enabled is False

            ext_exit.set()

        drv = asyncio.create_task(_driver())
        await asyncio.wait_for(
            run_voice_loop(
                settings=settings,
                agent=agent,  # type: ignore[arg-type]
                stt=_FakeSTT(),  # type: ignore[arg-type]
                tts=None,
                listener=listener,  # type: ignore[arg-type]
                thread_id="t-ui-sync",
                verifier=None,
                ui_bus=bus,
                external_exit=ext_exit,
            ),
            timeout=5.0,
        )
        await drv
        bus.unsubscribe(q_ui)

    asyncio.run(_run())


def test_hud_history_seeding_owner_rejection_dual_inputs_and_stopped_status(tmp_path: Path) -> None:
    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        wake_word="velan",
        wake_word_enabled=True,
        speaker_similarity_threshold=0.40,
    )

    class _FakeListener:
        def __init__(self, script: asyncio.Queue[Optional[bytes]]) -> None:
            self.script = script
            self.paused = False

        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def set_paused(self, paused: bool) -> None:
            self.paused = paused

        async def listen_utterance(self, timeout: float | None = None) -> bytes | None:
            try:
                return await asyncio.wait_for(self.script.get(), timeout=timeout or 0.05)
            except asyncio.TimeoutError:
                return None

    class _FakeVerifier:
        is_enrolled = True

        async def verify_wav_bytes_async(self, wav_bytes: bytes, barge_in: bool = False) -> tuple[bool, float]:
            if wav_bytes.startswith(b"STRANGER:"):
                return False, 0.18
            return True, 0.85

    class _FakeSTT:
        async def transcribe_wav_bytes(self, wav_bytes: bytes) -> str:
            return wav_bytes.decode("utf-8")

    class _FakeAgent:
        def __init__(self, sqlite_store: SQLiteMemoryStore) -> None:
            self.sqlite_store = sqlite_store
            self.calls: list[str] = []
            self.started = asyncio.Event()

        async def stream_user_input(
            self,
            text: str,
            sentence_queue: asyncio.Queue[Optional[str]],
            thread_id: Optional[str] = None,
        ) -> tuple[str, Optional[dict], bool]:
            from velan.agent.execution import checkpoint_if_active

            self.calls.append(text)
            self.started.set()
            if "slow" in text:
                for _ in range(40):
                    await asyncio.sleep(0.03)
                    await checkpoint_if_active()
            emit_ui_event("assistant_message", text=f"Reply: {text}")
            await sentence_queue.put(f"Reply: {text}")
            await sentence_queue.put(None)
            return f"Reply: {text}", None, True

        async def cleanup_stopped_turn(self, thread_id: Optional[str] = None) -> None:
            pass

    async def _run() -> None:
        sqlite_store = SQLiteMemoryStore(tmp_path / "hist.db")
        await sqlite_store.initialize()
        await sqlite_store.log_turn("t-hist", "user", "Previous question")
        await sqlite_store.log_turn("t-hist", "assistant", "Previous answer")

        bus = UIEventBus(think_enabled=True, wake_word_enabled=True)
        q_ui = bus.subscribe()
        utterances: asyncio.Queue[Optional[bytes]] = asyncio.Queue()
        listener = _FakeListener(utterances)
        agent = _FakeAgent(sqlite_store)
        ext_exit = asyncio.Event()

        async def _driver() -> None:
            await asyncio.sleep(0.1)
            snap = bus.get_snapshot()
            hist_texts = [item.get("text") for item in snap["feed"] if item.get("history")]
            assert hist_texts == ["Previous question", "Previous answer"]

            # 1) Non-owner speech triggers clear 'Owner voice not detected' HUD notice
            await utterances.put(b"STRANGER:hello velan")
            await asyncio.sleep(0.1)
            state_after_reject = bus.get_snapshot()["state"]
            assert "Owner voice not detected" in state_after_reject["voice_notice"]

            # 2) Valid owner voice input is tagged input_mode='voice'
            await utterances.put(b"Velan open calculator")
            await asyncio.sleep(0.15)
            assert "open calculator" in agent.calls

            # 3) Switch to Chat Only mode -> mutes mic; submit chat -> tagged input_mode='chat'
            bus.dispatch_command({"type": "set_input_mode", "mode": "chat"})
            await asyncio.sleep(0.05)
            assert listener.paused is True
            assert bus.get_snapshot()["state"]["input_mode"] == "chat"

            agent.started.clear()
            bus.dispatch_command({"type": "submit_text", "text": "run slow task"})
            await agent.started.wait()
            assert bus.get_snapshot()["state"]["status"] == "running"

            # 4) Click STOP -> status visibly stays 'stopped' right after stop
            bus.dispatch_command({"type": "control", "action": "stop"})
            await asyncio.sleep(0.12)
            assert bus.get_snapshot()["state"]["status"] == "stopped"

            ext_exit.set()

        drv = asyncio.create_task(_driver())
        await asyncio.wait_for(
            run_voice_loop(
                settings=settings,
                agent=agent,  # type: ignore[arg-type]
                stt=_FakeSTT(),  # type: ignore[arg-type]
                tts=None,
                listener=listener,  # type: ignore[arg-type]
                thread_id="t-hist",
                verifier=_FakeVerifier(),  # type: ignore[arg-type]
                ui_bus=bus,
                external_exit=ext_exit,
            ),
            timeout=5.0,
        )
        await drv

        events: list[dict[str, Any]] = []
        while not q_ui.empty():
            events.append(q_ui.get_nowait())
        user_msgs = [e for e in events if e["type"] == "user_message" and not e.get("history")]
        assert any(m["text"] == "open calculator" and m.get("input_mode") == "voice" for m in user_msgs)
        assert any(m["text"] == "run slow task" and m.get("input_mode") == "chat" for m in user_msgs)
        assert any(e["type"] == "voice_notice" and "Owner voice not detected" in e["text"] for e in events)
        bus.unsubscribe(q_ui)
        await sqlite_store.close()

    asyncio.run(_run())
