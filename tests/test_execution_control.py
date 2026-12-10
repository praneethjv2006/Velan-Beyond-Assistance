"""Tests for background listening, pause/continue/stop control, and CLI mode arguments."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Optional

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from velan.agent.execution import (
    ExecutionController,
    OperationStoppedError,
    ProactiveEventMonitor,
    checkpoint_if_active,
    classify_execution_control,
    parse_and_handle_timer_command,
    parse_proactive_event,
    split_execution_control_prefix,
    sync_checkpoint_if_active,
    use_controller,
)
from velan.agent.graph import VelanAgent
from velan.config import VelanSettings
from velan.main import run_text_loop, run_voice_loop
from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore


def test_classify_execution_control_variants() -> None:
    assert classify_execution_control("pause") == ("pause", False)
    assert classify_execution_control("Pause Velan.") == ("pause", True)
    assert classify_execution_control("Hey Velan, pause please") == ("pause", True)
    assert classify_execution_control("wait") == ("pause", False)
    assert classify_execution_control("wait velan") == ("pause", True)
    assert classify_execution_control("Velan, wait a second!") == ("pause", True)
    assert classify_execution_control("hold on") == ("pause", False)
    assert classify_execution_control("hey wait") == ("pause", False)
    assert classify_execution_control("pause villain") == ("pause", True)

    assert classify_execution_control("continue") == ("resume", False)
    assert classify_execution_control("okay, continue") == ("resume", False)
    assert classify_execution_control("continue velan") == ("resume", True)
    assert classify_execution_control("Velan continue") == ("resume", True)
    assert classify_execution_control("resume velan") == ("resume", True)
    assert classify_execution_control("go ahead") == ("resume", False)

    assert classify_execution_control("stop") == ("stop", False)
    assert classify_execution_control("stop now") == ("stop", False)
    assert classify_execution_control("okay stop") == ("stop", False)
    assert classify_execution_control("stop velan") == ("stop", True)
    assert classify_execution_control("Velan, stop it!") == ("stop", True)
    assert classify_execution_control("cancel that") == ("stop", False)
    assert classify_execution_control("abort velan") == ("stop", True)

    # Must not misclassify media commands, exit commands, or regular sentences
    assert classify_execution_control("pause music") == (None, False)
    assert classify_execution_control("pause video") == (None, False)
    assert classify_execution_control("stop listening") == (None, False)
    assert classify_execution_control("goodbye") == (None, False)
    assert classify_execution_control("open notepad") == (None, False)
    assert classify_execution_control("wait for the page to load") == (None, False)


def test_execution_controller_async_and_thread_checkpoints() -> None:
    async def _run() -> None:
        ctrl = ExecutionController()
        ctrl.begin()
        progress: list[str] = []

        async def _worker() -> None:
            with use_controller(ctrl):
                progress.append("step1")
                await checkpoint_if_active()
                await asyncio.to_thread(sync_checkpoint_if_active)
                progress.append("step2")

        task = asyncio.create_task(_worker())
        ctrl.set_task(task)
        await asyncio.sleep(0.02)
        assert progress == ["step1", "step2"]
        await task
        ctrl.finish()

        # Now test pause -> resume
        ctrl.begin()
        paused_progress: list[str] = []
        entered_pause = asyncio.Event()

        async def _pausable_worker() -> None:
            with use_controller(ctrl):
                paused_progress.append("before")
                entered_pause.set()
                await asyncio.sleep(0.03)
                await checkpoint_if_active()
                paused_progress.append("after")

        task2 = asyncio.create_task(_pausable_worker())
        ctrl.set_task(task2)
        await entered_pause.wait()
        assert ctrl.pause() is True
        await asyncio.sleep(0.06)
        assert paused_progress == ["before"]
        assert ctrl.resume() is True
        await task2
        assert paused_progress == ["before", "after"]
        ctrl.finish()

        # Now test pause -> stop raises OperationStoppedError / CancelledError
        ctrl.begin()
        stopped_flag = False
        started_ev = asyncio.Event()

        async def _stoppable_worker() -> None:
            with use_controller(ctrl):
                started_ev.set()
                await asyncio.sleep(0.02)
                await checkpoint_if_active()

        task3 = asyncio.create_task(_stoppable_worker())
        ctrl.set_task(task3)
        await started_ev.wait()
        ctrl.pause()
        await asyncio.sleep(0.04)
        ctrl.stop()
        try:
            await task3
        except (OperationStoppedError, asyncio.CancelledError):
            stopped_flag = True
        assert stopped_flag is True
        ctrl.finish()

    asyncio.run(_run())


class _ScriptedSlowModel(BaseChatModel):
    responses: list[AIMessage]
    idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-slow"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_ScriptedSlowModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        out = self.responses[min(self.idx, len(self.responses) - 1)]
        self.idx += 1
        return ChatResult(generations=[ChatGeneration(message=out)])


def test_agent_cleanup_stopped_turn_repairs_dangling_tool_calls(tmp_path: Path) -> None:
    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        checkpoint_db_path=tmp_path / "data" / "checkpoints.db",
        memory_db_path=tmp_path / "data" / "memory.db",
        fast_path_enabled=False,
    )
    settings.ensure_directories()

    model = _ScriptedSlowModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "get_volume", "args": {}, "id": "tc_1", "type": "tool_call"}],
            ),
            AIMessage(content="Volume checked."),
            AIMessage(content="All good now."),
        ]
    )

    async def _run() -> None:
        sqlite_store = SQLiteMemoryStore(settings.memory_db_path)
        sem = SemanticMemoryStore(settings.chroma_dir, enabled=False)
        agent = VelanAgent(settings, sqlite_store, sem, llm=model)
        await agent.initialize()

        ctrl = ExecutionController()
        ctrl.begin()
        q: asyncio.Queue[Optional[str]] = asyncio.Queue()

        # Stop right after agent_node produces a tool call (before safe_tools_node runs)
        orig_checkpoint = ctrl.checkpoint

        calls = 0

        async def _stop_on_second_checkpoint() -> None:
            nonlocal calls
            calls += 1
            if calls >= 2:
                ctrl.stop()
            await orig_checkpoint()

        ctrl.checkpoint = _stop_on_second_checkpoint  # type: ignore[method-assign]

        with pytest.raises(OperationStoppedError):
            with use_controller(ctrl):
                await agent.stream_user_input("Check volume", sentence_queue=q, thread_id="t-stop")

        await agent.cleanup_stopped_turn("t-stop")
        ctrl.finish()

        # Next turn on the same thread must succeed cleanly without dangling tool_calls error
        q2: asyncio.Queue[Optional[str]] = asyncio.Queue()
        model.idx = 2
        reply, pending, _ = await agent.stream_user_input("Hello again", sentence_queue=q2, thread_id="t-stop")
        assert pending is None
        assert reply == "All good now."
        await agent.close()

    asyncio.run(_run())


def test_voice_loop_listens_during_operation_and_handles_pause_continue_stop(tmp_path: Path) -> None:
    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        wake_word="velan",
        wake_word_enabled=True,
        follow_up_window_s=20.0,
    )

    class _FakeListener:
        def __init__(self, script: asyncio.Queue[Optional[bytes]]) -> None:
            self.script = script
            self.paused = False
            self.started = False
            self.stopped = False

        async def start(self) -> None:
            self.started = True

        async def stop(self) -> None:
            self.stopped = True

        def set_paused(self, paused: bool) -> None:
            self.paused = paused

        async def listen_utterance(self, timeout: float | None = None) -> bytes | None:
            try:
                return await asyncio.wait_for(self.script.get(), timeout=timeout or 0.1)
            except asyncio.TimeoutError:
                return None

    class _FakeSTT:
        async def transcribe_wav_bytes(self, wav_bytes: bytes) -> str:
            return wav_bytes.decode("utf-8")

    class _FakeAgent:
        def __init__(self) -> None:
            self.events: list[str] = []
            self.op1_started = asyncio.Event()
            self.op2_started = asyncio.Event()
            self.cleaned_up = 0

        async def stream_user_input(
            self,
            text: str,
            sentence_queue: asyncio.Queue[Optional[str]],
            thread_id: Optional[str] = None,
        ) -> tuple[str, Optional[dict], bool]:
            if "first" in text:
                self.events.append("op1_start")
                self.op1_started.set()
                await asyncio.sleep(0.05)
                await checkpoint_if_active()
                self.events.append("op1_done")
                await sentence_queue.put("First done.")
                await sentence_queue.put(None)
                return "First done.", None, True

            self.events.append("op2_start")
            self.op2_started.set()
            for _ in range(20):
                await asyncio.sleep(0.03)
                await checkpoint_if_active()
            self.events.append("op2_done")
            await sentence_queue.put("Second done.")
            await sentence_queue.put(None)
            return "Second done.", None, True

        async def cleanup_stopped_turn(self, thread_id: Optional[str] = None) -> None:
            self.cleaned_up += 1
            self.events.append("op2_cleaned")

    async def _run() -> None:
        utterances: asyncio.Queue[Optional[bytes]] = asyncio.Queue()
        listener = _FakeListener(utterances)
        stt = _FakeSTT()
        agent = _FakeAgent()

        async def _driver() -> None:
            await utterances.put(b"Velan, do first task")
            await agent.op1_started.wait()
            # While op1 is running, say pause/wait without wake word
            await utterances.put(b"wait velan")
            await asyncio.sleep(0.12)
            assert agent.events == ["op1_start"]
            # Resume op1
            await utterances.put(b"continue velan")
            await asyncio.sleep(0.12)
            assert agent.events == ["op1_start", "op1_done"]

            # Start op2 (in follow-up window) and then stop it mid-flight
            await utterances.put(b"do second task")
            await agent.op2_started.wait()
            await utterances.put(b"stop")
            await asyncio.sleep(0.12)
            assert "op2_done" not in agent.events
            assert agent.cleaned_up == 1

            # Exit cleanly
            await utterances.put(b"goodbye")

        driver_task = asyncio.create_task(_driver())
        await asyncio.wait_for(
            run_voice_loop(
                settings=settings,
                agent=agent,  # type: ignore[arg-type]
                stt=stt,  # type: ignore[arg-type]
                tts=None,
                listener=listener,  # type: ignore[arg-type]
                thread_id="t-voice",
                verifier=None,
            ),
            timeout=5.0,
        )
        await driver_task
        assert listener.stopped is True

    asyncio.run(_run())


def test_text_loop_concurrent_pause_continue_stop(tmp_path: Path, monkeypatch) -> None:
    class _FakeAgent:
        def __init__(self) -> None:
            self.events: list[str] = []
            self.op1_started = asyncio.Event()
            self.op2_started = asyncio.Event()
            self.cleaned = 0

        async def stream_user_input(
            self,
            text: str,
            sentence_queue: asyncio.Queue[Optional[str]],
            thread_id: Optional[str] = None,
        ) -> tuple[str, Optional[dict], bool]:
            if "task1" in text:
                self.events.append("t1_start")
                self.op1_started.set()
                await asyncio.sleep(0.05)
                await checkpoint_if_active()
                self.events.append("t1_done")
                await sentence_queue.put("Task 1 done.")
                await sentence_queue.put(None)
                return "Task 1 done.", None, True

            self.events.append("t2_start")
            self.op2_started.set()
            for _ in range(20):
                await asyncio.sleep(0.03)
                await checkpoint_if_active()
            self.events.append("t2_done")
            await sentence_queue.put("Task 2 done.")
            await sentence_queue.put(None)
            return "Task 2 done.", None, True

        async def cleanup_stopped_turn(self, thread_id: Optional[str] = None) -> None:
            self.cleaned += 1

    async def _run() -> None:
        sqlite_store = SQLiteMemoryStore(tmp_path / "text_mem.db")
        agent = _FakeAgent()
        input_queue: asyncio.Queue[str] = asyncio.Queue()

        def _fake_input(_prompt: str = "") -> str:
            # Wait synchronously on a queue via thread-safe busy wait
            import time

            while input_queue.empty():
                time.sleep(0.01)
            return input_queue.get_nowait()

        monkeypatch.setattr("builtins.input", _fake_input)

        async def _driver() -> None:
            await input_queue.put("run task1")
            await agent.op1_started.wait()
            await input_queue.put("pause")
            await asyncio.sleep(0.1)
            assert agent.events == ["t1_start"]
            await input_queue.put("continue")
            await asyncio.sleep(0.1)
            assert agent.events == ["t1_start", "t1_done"]

            await input_queue.put("run task2")
            await agent.op2_started.wait()
            await input_queue.put("stop")
            await asyncio.sleep(0.1)
            assert "t2_done" not in agent.events
            assert agent.cleaned == 1
            await input_queue.put("/exit")

        driver_task = asyncio.create_task(_driver())
        await asyncio.wait_for(
            run_text_loop(agent, None, sqlite_store, "t-text"),  # type: ignore[arg-type]
            timeout=5.0,
        )
        await driver_task
        await sqlite_store.close()

    asyncio.run(_run())


def test_live_context_injection_during_running_agent(tmp_path: Path) -> None:
    from typing import AsyncIterator
    from langchain_core.messages import AIMessageChunk, HumanMessage
    from langchain_core.outputs import ChatGenerationChunk

    observed_calls: list[list[str]] = []
    first_call_started = asyncio.Event()

    class _SlowStreamingModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "slow-streaming"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_SlowStreamingModel":
            return self

        def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="fallback"))])

        async def _astream(
            self,
            messages: list[BaseMessage],
            stop: Optional[list[str]] = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> AsyncIterator[ChatGenerationChunk]:
            human_contents = [str(m.content) for m in messages if isinstance(m, HumanMessage)]
            observed_calls.append(human_contents)
            if len(observed_calls) == 1:
                first_call_started.set()
                await asyncio.sleep(0.35)
                yield ChatGenerationChunk(message=AIMessageChunk(content="Stale poem."))
            else:
                yield ChatGenerationChunk(message=AIMessageChunk(content="Summer poem in two lines."))

    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        checkpoint_db_path=tmp_path / "data" / "cp_live.db",
        memory_db_path=tmp_path / "data" / "mem_live.db",
        fast_path_enabled=False,
    )
    settings.ensure_directories()

    async def _run() -> None:
        agent = VelanAgent(
            settings,
            SQLiteMemoryStore(settings.memory_db_path),
            SemanticMemoryStore(settings.chroma_dir, enabled=False),
            llm=_SlowStreamingModel(),
        )
        await agent.initialize()
        ctrl = ExecutionController()
        ctrl.begin()
        q: asyncio.Queue[Optional[str]] = asyncio.Queue()

        async def _injector() -> None:
            await first_call_started.wait()
            await asyncio.sleep(0.03)
            assert ctrl.inject_message("make it two lines about summer") is True

        inj_task = asyncio.create_task(_injector())
        with use_controller(ctrl):
            reply, pending, _ = await agent.stream_user_input(
                "Write a poem",
                sentence_queue=q,
                thread_id="live-steer",
            )
        await inj_task
        ctrl.finish()

        assert pending is None
        assert reply == "Summer poem in two lines."
        # First call had only initial message; second call immediately combined initial + live message
        assert len(observed_calls) == 2
        assert observed_calls[0] == ["Write a poem"]
        assert observed_calls[1] == ["Write a poem", "make it two lines about summer"]
        await agent.close()

    asyncio.run(_run())


def test_voice_loop_injects_live_speech_without_wake_word(tmp_path: Path) -> None:
    from velan.agent.execution import get_current_controller

    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        wake_word="velan",
        wake_word_enabled=True,
        follow_up_window_s=20.0,
    )

    class _FakeListener:
        def __init__(self, script: asyncio.Queue[Optional[bytes]]) -> None:
            self.script = script

        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def set_paused(self, paused: bool) -> None:
            pass

        async def listen_utterance(self, timeout: float | None = None) -> bytes | None:
            try:
                return await asyncio.wait_for(self.script.get(), timeout=timeout or 0.1)
            except asyncio.TimeoutError:
                return None

    class _FakeSTT:
        async def transcribe_wav_bytes(self, wav_bytes: bytes) -> str:
            return wav_bytes.decode("utf-8")

    class _FakeAgent:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.injected_seen: list[str] = []

        async def stream_user_input(
            self,
            text: str,
            sentence_queue: asyncio.Queue[Optional[str]],
            thread_id: Optional[str] = None,
        ) -> tuple[str, Optional[dict], bool]:
            self.started.set()
            ctrl = get_current_controller()
            assert ctrl is not None
            await ctrl.wait_for_steer()
            self.injected_seen.extend(ctrl.drain_injected_messages())
            await sentence_queue.put("Combined done.")
            await sentence_queue.put(None)
            return "Combined done.", None, True

        async def cleanup_stopped_turn(self, thread_id: Optional[str] = None) -> None:
            pass

    async def _run() -> None:
        utterances: asyncio.Queue[Optional[bytes]] = asyncio.Queue()
        agent = _FakeAgent()

        async def _driver() -> None:
            await utterances.put(b"Velan, start task")
            await agent.started.wait()
            # Speak without wake word while agent is running -> must go directly into active context
            await utterances.put(b"also include weather")
            await asyncio.sleep(0.1)
            await utterances.put(b"goodbye")

        drv = asyncio.create_task(_driver())
        await asyncio.wait_for(
            run_voice_loop(
                settings=settings,
                agent=agent,  # type: ignore[arg-type]
                stt=_FakeSTT(),  # type: ignore[arg-type]
                tts=None,
                listener=_FakeListener(utterances),  # type: ignore[arg-type]
                thread_id="t-live",
                verifier=None,
            ),
            timeout=5.0,
        )
        await drv
        assert agent.injected_seen == ["also include weather"]

    asyncio.run(_run())


def test_split_execution_control_prefix_variants() -> None:
    assert split_execution_control_prefix("wait") == ("pause", False, "")
    assert split_execution_control_prefix("wait, wrong movie, correct movie is Interstellar") == (
        "pause",
        False,
        "wrong movie, correct movie is Interstellar",
    )
    assert split_execution_control_prefix("wait wrong movie it is Kalki") == (
        "pause",
        False,
        "wrong movie it is Kalki",
    )
    assert split_execution_control_prefix("Hey Velan, pause, check RRR instead") == (
        "pause",
        True,
        "check RRR instead",
    )
    assert split_execution_control_prefix("wait for the page to load") == (None, False, "")
    assert split_execution_control_prefix("pause music") == (None, False, "")
    assert split_execution_control_prefix("pause the video") == (None, False, "")


def test_voice_loop_wait_stops_tts_and_resteers_llm_with_new_input(tmp_path: Path) -> None:
    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        wake_word="velan",
        wake_word_enabled=True,
        follow_up_window_s=20.0,
    )

    class _FakeListener:
        def __init__(self, script: asyncio.Queue[Optional[bytes]]) -> None:
            self.script = script
            self.pause_calls: list[bool] = []

        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def set_paused(self, paused: bool) -> None:
            self.pause_calls.append(paused)

        async def listen_utterance(self, timeout: float | None = None) -> bytes | None:
            try:
                return await asyncio.wait_for(self.script.get(), timeout=timeout or 0.1)
            except asyncio.TimeoutError:
                return None

    class _FakeSTT:
        async def transcribe_wav_bytes(self, wav_bytes: bytes) -> str:
            return wav_bytes.decode("utf-8")

    class _FakeTTS:
        def __init__(self) -> None:
            self.is_speaking = False
            self.paused_called = asyncio.Event()
            self.interrupted_called = 0
            self.speaking_started = asyncio.Event()
            self.spoken_sentences: list[str] = []
            self._resume = asyncio.Event()
            self._resume.set()
            self._stop = False

        def pause_queue(self) -> None:
            self._resume.clear()
            self.paused_called.set()

        def resume_queue(self) -> None:
            self._resume.set()

        def interrupt_current_output(self) -> None:
            self.interrupted_called += 1
            self.is_speaking = False

        def stop_speaking(self) -> None:
            self._stop = True
            self._resume.set()
            self.is_speaking = False

        def is_likely_echo(self, transcript: str) -> bool:
            return False

        async def speak(self, text: str, on_start=None, on_end=None) -> None:
            self.spoken_sentences.append(text)

        async def speak_sentence_queue(self, sentence_queue, on_start=None, on_end=None) -> None:
            # Verify barge-in mode did not mute the mic listener during answer playback
            assert on_start is None and on_end is None
            self._stop = False
            self._resume.set()
            try:
                while not self._stop:
                    await self._resume.wait()
                    if self._stop:
                        break
                    item = await sentence_queue.get()
                    if item is None:
                        break
                    self.is_speaking = True
                    self.speaking_started.set()
                    self.spoken_sentences.append(item)
                    await asyncio.sleep(0.15)
                    await self._resume.wait()
                    self.is_speaking = False
            finally:
                self.is_speaking = False

    class _FakeAgent:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        async def stream_user_input(
            self,
            text: str,
            sentence_queue: asyncio.Queue[Optional[str]],
            thread_id: Optional[str] = None,
        ) -> tuple[str, Optional[dict], bool]:
            self.calls.append((text, thread_id or ""))
            if "pushpa" in text.lower():
                await sentence_queue.put("Pushpa is a 2021 action drama.")
                await sentence_queue.put("It continues for several sentences.")
                await sentence_queue.put(None)
                return "Pushpa is a 2021 action drama.", None, True
            if "interstellar" in text.lower():
                await sentence_queue.put("Interstellar is a 2014 sci-fi movie.")
                await sentence_queue.put(None)
                return "Interstellar is a 2014 sci-fi movie.", None, True
            await sentence_queue.put("Kalki 2898 AD is a 2024 sci-fi film.")
            await sentence_queue.put(None)
            return "Kalki 2898 AD is a 2024 sci-fi film.", None, True

        async def cleanup_stopped_turn(self, thread_id: Optional[str] = None) -> None:
            pass

    async def _run() -> None:
        utterances: asyncio.Queue[Optional[bytes]] = asyncio.Queue()
        listener = _FakeListener(utterances)
        tts = _FakeTTS()
        agent = _FakeAgent()

        async def _driver() -> None:
            # Scenario A: two-step "wait" -> pauses TTS -> then user gives correction while paused
            await utterances.put(b"Velan, tell me about Pushpa")
            await tts.speaking_started.wait()
            await utterances.put(b"wait")
            await tts.paused_called.wait()
            await asyncio.sleep(0.05)
            # Wrong second sentence must NOT have been spoken while paused
            assert "It continues for several sentences." not in tts.spoken_sentences
            await utterances.put(b"wrong movie, correct movie is Interstellar")
            await asyncio.sleep(0.25)

            # Scenario B: single-utterance "wait, wrong movie..." during TTS playback
            tts.speaking_started.clear()
            await utterances.put(b"tell me about Pushpa")
            await tts.speaking_started.wait()
            await utterances.put(b"wait, wrong movie, check Kalki")
            await asyncio.sleep(0.25)

            await utterances.put(b"goodbye")

        drv = asyncio.create_task(_driver())
        await asyncio.wait_for(
            run_voice_loop(
                settings=settings,
                agent=agent,  # type: ignore[arg-type]
                stt=_FakeSTT(),  # type: ignore[arg-type]
                tts=tts,  # type: ignore[arg-type]
                listener=listener,  # type: ignore[arg-type]
                thread_id="t-barge",
                verifier=None,
            ),
            timeout=5.0,
        )
        await drv

        assert agent.calls == [
            ("tell me about Pushpa", "t-barge"),
            ("wrong movie, correct movie is Interstellar", "t-barge"),
            ("tell me about Pushpa", "t-barge"),
            ("wrong movie, check Kalki", "t-barge"),
        ]
        assert "Interstellar is a 2014 sci-fi movie." in tts.spoken_sentences
        assert "Kalki 2898 AD is a 2024 sci-fi film." in tts.spoken_sentences
        assert tts.interrupted_called >= 2

    asyncio.run(_run())


def test_proactive_background_event_injection_idle_and_running() -> None:
    async def _run() -> None:
        q: asyncio.Queue[Optional[str]] = asyncio.Queue(maxsize=8)
        ctrl = ExecutionController()
        ctrl.bind_idle_queue(q)

        # 1) While idle -> goes onto the main idle command_queue
        assert ctrl.inject_background_event("Battery is at 12%.", source="battery") is True
        idle_item = q.get_nowait()
        assert parse_proactive_event(idle_item) == ("battery", "Battery is at 12%.")

        # 2) While running -> injects live into _injected_messages
        ctrl.begin()
        assert ctrl.inject_background_event("Download finished: model.bin.", source="download") is True
        assert q.empty()
        live = ctrl.drain_injected_messages()
        assert live == ["[Background Event (download)] Download finished: model.bin."]

        # 3) While awaiting confirmation -> queued onto idle_queue so finish() won't discard it
        ctrl.set_awaiting_confirmation(True)
        assert ctrl.inject_background_event("Timer 'tea' expired.", source="timer") is True
        assert parse_proactive_event(q.get_nowait()) == ("timer", "Timer 'tea' expired.")
        ctrl.finish()

        # 4) Deterministic timer commands & timer expiration
        reply_set = parse_and_handle_timer_command("set a timer for 0.1 seconds for coffee", ctrl)
        assert reply_set is not None and "coffee" in reply_set
        assert len(ctrl.list_timers()) == 1

        expired_payload = await asyncio.wait_for(q.get(), timeout=1.5)
        parsed = parse_proactive_event(expired_payload)
        assert parsed is not None
        assert parsed[0] == "timer"
        assert "coffee" in parsed[1]

        # Schedule & cancel another timer
        ctrl.schedule_timer(60.0, label="break")
        assert len(ctrl.list_timers()) == 1
        assert "Cancelled 1 timer." == parse_and_handle_timer_command("cancel timer break", ctrl)
        assert ctrl.list_timers() == []
        ctrl.cancel_all_timers()

    asyncio.run(_run())


def test_proactive_event_monitor_battery_and_downloads(tmp_path: Path) -> None:
    from types import SimpleNamespace

    async def _run() -> None:
        dl_dir = tmp_path / "Downloads"
        dl_dir.mkdir(parents=True)
        existing_file = dl_dir / "old_file.zip"
        existing_file.write_bytes(b"x" * 2048)

        battery_state = {"percent": 45, "plugged": False}
        q: asyncio.Queue[Optional[str]] = asyncio.Queue(maxsize=16)
        ctrl = ExecutionController()
        ctrl.bind_idle_queue(q)

        monitor = ProactiveEventMonitor(
            ctrl,
            downloads_dir=dl_dir,
            battery_threshold=15,
            poll_interval_s=0.05,
            download_settle_s=0.2,
            min_download_bytes=1024,
            min_download_age_s=0.1,
            battery_fn=lambda: SimpleNamespace(
                percent=battery_state["percent"],
                power_plugged=battery_state["plugged"],
            ),
        )

        # Existing downloads must not trigger alerts; battery at 45% must not alert
        assert monitor.check_battery_once() is None
        assert monitor.check_downloads_once(now=1.0) == []

        # Drop battery below 15% unplugged -> emits one-shot alert
        battery_state["percent"] = 14
        alert1 = monitor.check_battery_once()
        assert alert1 is not None and "14%" in alert1
        assert monitor.check_battery_once() is None  # no repeat spam while still low

        # Plug in -> resets hysteresis; unplug at 11% -> alerts again
        battery_state["plugged"] = True
        assert monitor.check_battery_once() is None
        battery_state["plugged"] = False
        battery_state["percent"] = 11
        alert2 = monitor.check_battery_once()
        assert alert2 is not None and "11%" in alert2

        # Simulate browser .crdownload completing into final file
        cr = dl_dir / "installer.exe.crdownload"
        cr.write_bytes(b"a" * 512)
        assert monitor.check_downloads_once(now=10.0) == []
        cr.unlink()
        (dl_dir / "installer.exe").write_bytes(b"b" * 2048)
        done1 = monitor.check_downloads_once(now=10.3)
        assert len(done1) == 1 and "installer.exe" in done1[0]

        # Simulate direct file appearing and stabilizing
        iso = dl_dir / "ubuntu.iso"
        iso.write_bytes(b"c" * 2048)
        assert monitor.check_downloads_once(now=20.0) == []
        assert monitor.check_downloads_once(now=20.25) == [
            "Download finished: ubuntu.iso (2 KB) in Downloads."
        ]

        # Drain queued events and verify payloads
        drained: list[tuple[str, str]] = []
        while not q.empty():
            parsed = parse_proactive_event(q.get_nowait())
            assert parsed is not None
            drained.append(parsed)
        assert [src for src, _ in drained] == ["battery", "battery", "download", "download"]

    asyncio.run(_run())


def test_text_loop_receives_proactive_timer_and_battery_events(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    from velan.agent import execution as exec_mod

    class _FakeAgent:
        def __init__(self) -> None:
            self.received: list[str] = []
            self.done_event = asyncio.Event()

        async def stream_user_input(
            self,
            text: str,
            sentence_queue: asyncio.Queue[Optional[str]],
            thread_id: Optional[str] = None,
        ) -> tuple[str, Optional[dict], bool]:
            self.received.append(text)
            if len(self.received) >= 2:
                self.done_event.set()
            await sentence_queue.put("Noted.")
            await sentence_queue.put(None)
            return "Noted.", None, True

        async def cleanup_stopped_turn(self, thread_id: Optional[str] = None) -> None:
            pass

    monkeypatch.setattr(
        exec_mod.psutil,
        "sensors_battery",
        lambda: SimpleNamespace(percent=12, power_plugged=False),
    )
    orig_init = ProactiveEventMonitor.__init__

    def _fast_monitor_init(self, controller, **kwargs):
        kwargs.setdefault("poll_interval_s", 0.05)
        kwargs.setdefault("downloads_dir", tmp_path / "Downloads")
        orig_init(self, controller, **kwargs)

    monkeypatch.setattr(ProactiveEventMonitor, "__init__", _fast_monitor_init)

    async def _run() -> None:
        sqlite_store = SQLiteMemoryStore(tmp_path / "proactive_mem.db")
        agent = _FakeAgent()
        input_queue: asyncio.Queue[str] = asyncio.Queue()

        def _fake_input(_prompt: str = "") -> str:
            import time

            while input_queue.empty():
                time.sleep(0.01)
            return input_queue.get_nowait()

        monkeypatch.setattr("builtins.input", _fake_input)

        async def _driver() -> None:
            await input_queue.put("set a timer for 0.1 seconds for tea")
            await asyncio.wait_for(agent.done_event.wait(), timeout=2.5)
            await input_queue.put("/exit")

        drv = asyncio.create_task(_driver())
        await asyncio.wait_for(
            run_text_loop(agent, None, sqlite_store, "t-proactive"),  # type: ignore[arg-type]
            timeout=5.0,
        )
        await drv
        await sqlite_store.close()

        combined = "\n".join(agent.received)
        assert "Background Event (battery)" in combined and "12%" in combined
        assert "Background Event (timer)" in combined and "tea" in combined

    asyncio.run(_run())
