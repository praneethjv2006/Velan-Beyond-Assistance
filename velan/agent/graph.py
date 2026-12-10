"""LangGraph orchestration with Qwen 3.5 4B (Ollama), SQLite checkpointing, streaming, and confirmation gates."""

from __future__ import annotations

import asyncio
import logging
import re
from contextlib import AsyncExitStack
from typing import Any, Literal, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from velan.agent.execution import (
    ExecutionController,
    OperationStoppedError,
    checkpoint_if_active,
    get_current_controller,
)
from velan.agent.fast_path import try_fast_path
from velan.agent.prompts import build_system_prompt
from velan.agent.state import VelanState
from velan.config import VelanSettings
from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore
from velan.tools.registry import build_tool_bundle, select_tools_for_messages
from velan.tools.safety import PermissionLevel, evaluate_tool_call
from velan.tools.screen_reader import get_cached_screen_element
from velan.ui.events import emit_ui_event, get_current_ui_bus

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])(?:\s+|$)|\n+")
_PARALLEL_SAFE_TOOLS: frozenset[str] = frozenset(
    {
        "get_system_info",
        "get_volume",
        "list_windows",
        "get_mouse_position",
        "list_directory",
        "read_text_file",
        "find_path",
        "recall_facts",
        "list_routines",
        "web_find_official_site",
        "read_screen",
        "set_volume",
        "open_website",
        "search_google",
        "search_youtube",
    }
)


def _is_parallel_safe_call(tool_name: str, args: dict[str, Any]) -> bool:
    if tool_name not in _PARALLEL_SAFE_TOOLS:
        return False
    if tool_name == "read_text_file" and str(args.get("open_in_app", "none")).lower() != "none":
        return False
    return True


def select_recent_window(messages: list[AnyMessage], max_messages: int) -> list[AnyMessage]:
    """Return a recent slice of messages starting at a HumanMessage boundary and trim stale ToolMessages."""
    if len(messages) <= max_messages:
        window = list(messages)
    else:
        raw_window = list(messages[-max_messages:])
        start_idx = next((idx for idx, msg in enumerate(raw_window) if isinstance(msg, HumanMessage)), None)
        if start_idx is not None:
            window = raw_window[start_idx:]
        else:
            last_h = next((idx for idx in range(len(messages) - 1, -1, -1) if isinstance(messages[idx], HumanMessage)), None)
            window = list(messages[last_h:]) if last_h is not None else raw_window

    last_human_idx = next(
        (idx for idx in range(len(window) - 1, -1, -1) if isinstance(window[idx], HumanMessage)),
        -1,
    )
    compacted: list[AnyMessage] = []
    for idx, msg in enumerate(window):
        if idx < last_human_idx and isinstance(msg, ToolMessage) and isinstance(msg.content, str) and len(msg.content) > 180:
            compacted.append(
                ToolMessage(
                    content=msg.content[:150].rstrip() + "...[trimmed]",
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                )
            )
        else:
            compacted.append(msg)
    return compacted


def _parse_confirmation(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    tokens = re.findall(r"[a-z']+", str(value).lower())
    if not tokens:
        return False
    negatives = {"no", "nope", "nah", "cancel", "stop", "never", "not", "don't", "dont", "abort", "false"}
    if any(t in negatives for t in tokens):
        return False
    joined = " ".join(tokens)
    if any(p in joined for p in ("go ahead", "do it")):
        return True
    positives = {"y", "yes", "yeah", "yep", "confirm", "confirmed", "sure", "ok", "okay", "proceed", "true"}
    return any(t in positives for t in tokens)


class VelanAgent:
    """Async LangGraph agent manager with persistent SQLite checkpointing and sentence streaming."""

    def __init__(
        self,
        settings: VelanSettings,
        sqlite_store: SQLiteMemoryStore,
        semantic_store: SemanticMemoryStore,
        llm: Optional[BaseChatModel] = None,
    ) -> None:
        self.settings = settings
        self.sqlite_store = sqlite_store
        self.semantic_store = semantic_store
        bundle = build_tool_bundle(settings, sqlite_store, semantic_store)
        self.tools = bundle.tools
        self.browser_manager = bundle.browser_manager
        self.whatsapp_manager = bundle.whatsapp_manager
        self.tool_map = {t.name: t for t in self.tools}

        self._custom_llm = llm
        self.llm: BaseChatModel = llm or ChatOllama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=settings.ollama_temperature,
            num_ctx=settings.ollama_num_ctx,
            num_predict=settings.ollama_num_predict,
            num_thread=settings.ollama_num_thread,
            keep_alive=settings.ollama_keep_alive,
            reasoning=settings.ollama_reasoning,
        )
        self._reasoning_llm: Optional[BaseChatModel] = None
        self._fast_llm: Optional[BaseChatModel] = None
        self._bound_cache: dict[frozenset[str], Any] = {}
        self._reasoning_bound_cache: dict[frozenset[str], Any] = {}
        self._fast_bound_cache: dict[frozenset[str], Any] = {}
        self._current_turn_steps: dict[str, list[dict[str, Any]]] = {}
        self._last_successful_steps: dict[str, list[dict[str, Any]]] = {}

        self._exit_stack: Optional[AsyncExitStack] = None
        self._checkpointer: Optional[AsyncSqliteSaver] = None
        self._graph: Optional[Any] = None

    async def initialize(self) -> None:
        """Open SQLite stores and compile the LangGraph StateGraph with AsyncSqliteSaver."""
        if self._graph is not None:
            return
        await self.sqlite_store.initialize()
        await self.semantic_store.initialize()

        self._exit_stack = AsyncExitStack()
        self._checkpointer = await self._exit_stack.enter_async_context(
            AsyncSqliteSaver.from_conn_string(str(self.settings.checkpoint_db_path))
        )
        self._graph = self._build_graph().compile(checkpointer=self._checkpointer)

    async def warmup(self) -> None:
        """Pre-load the Ollama model + static system prompt KV-cache prefix with 1-token prefill."""
        try:
            facts = await self.sqlite_store.search_facts("", limit=10) if self.sqlite_store._conn is not None else []
            sys_prompt = build_system_prompt(facts=facts, semantic_snippets=None)
            runner = self.llm.bind(num_predict=1) if self._custom_llm is None else self.llm
            await runner.ainvoke([SystemMessage(content=sys_prompt), HumanMessage(content="OK")])
        except Exception as exc:
            logger.debug("Ollama warmup skipped/failed: %s", exc)

    async def close(self) -> None:
        """Close the SQLite checkpointer, browser session, and memory store cleanly."""
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
            self._exit_stack = None
            self._checkpointer = None
            self._graph = None
        await self.browser_manager.close()
        await self.sqlite_store.close()

    def _build_graph(self) -> StateGraph:
        settings = self.settings
        tools = self.tools
        tool_map = self.tool_map
        sqlite_store = self.sqlite_store
        semantic_store = self.semantic_store

        def _active_llm_and_cache() -> tuple[BaseChatModel, dict[frozenset[str], Any]]:
            if self._custom_llm is not None:
                return self.llm, self._bound_cache
            ui_bus = get_current_ui_bus()
            want_reasoning = ui_bus.think_enabled if ui_bus is not None else settings.ollama_reasoning
            if want_reasoning == settings.ollama_reasoning:
                return self.llm, self._bound_cache
            if want_reasoning:
                if self._reasoning_llm is None:
                    self._reasoning_llm = ChatOllama(
                        base_url=settings.ollama_base_url,
                        model=settings.ollama_model,
                        temperature=settings.ollama_temperature,
                        num_ctx=settings.ollama_num_ctx,
                        num_predict=settings.ollama_reasoning_num_predict,
                        num_thread=settings.ollama_num_thread,
                        keep_alive=settings.ollama_keep_alive,
                        reasoning=True,
                    )
                return self._reasoning_llm, self._reasoning_bound_cache
            if self._fast_llm is None:
                self._fast_llm = ChatOllama(
                    base_url=settings.ollama_base_url,
                    model=settings.ollama_model,
                    temperature=settings.ollama_temperature,
                    num_ctx=settings.ollama_num_ctx,
                    num_predict=settings.ollama_num_predict,
                    num_thread=settings.ollama_num_thread,
                    keep_alive=settings.ollama_keep_alive,
                    reasoning=False,
                )
            return self._fast_llm, self._fast_bound_cache

        async def _run_llm_with_live_steer(
            sys_prompt: str,
            local_window: list[AnyMessage],
            tid: str,
        ) -> tuple[AIMessage, list[HumanMessage]]:
            ctrl = get_current_controller()
            ui_bus = get_current_ui_bus()
            injected_humans: list[HumanMessage] = []

            while True:
                await checkpoint_if_active()
                if ctrl is not None and ctrl.has_injected_messages():
                    for txt in ctrl.drain_injected_messages():
                        hm = HumanMessage(content=txt)
                        injected_humans.append(hm)
                        local_window.append(hm)
                        if tid:
                            await sqlite_store.log_turn(tid, "user", txt)

                active_llm, bound_cache = _active_llm_and_cache()
                scoped_tools = select_tools_for_messages(local_window, tools)
                if not scoped_tools:
                    runner = active_llm
                else:
                    key = frozenset(t.name for t in scoped_tools)
                    runner = bound_cache.get(key)
                    if runner is None:
                        runner = active_llm.bind_tools(scoped_tools)
                        bound_cache[key] = runner

                if ui_bus is not None:
                    ui_bus.update_state(status="thinking", detail="Reasoning...")
                    if scoped_tools:
                        tool_names = ", ".join(t.name for t in scoped_tools[:6])
                        ui_bus.publish("thinking_delta", delta=f"[Scope: {tool_names}]\n")

                stream_iter = runner.astream([SystemMessage(content=sys_prompt), *local_window])
                acc: Optional[AIMessageChunk] = None
                steered = False
                thinking_chunks: list[str] = []
                thinking_active = False

                def _emit_chunk_thinking(ch: AIMessageChunk) -> None:
                    nonlocal thinking_active
                    if ui_bus is None:
                        return
                    reasoning_piece = (ch.additional_kwargs or {}).get("reasoning_content")
                    if isinstance(reasoning_piece, str) and reasoning_piece:
                        if not thinking_active:
                            thinking_active = True
                            ui_bus.update_state(status="thinking", detail="Thinking...")
                        thinking_chunks.append(reasoning_piece)
                        ui_bus.publish("thinking_delta", delta=reasoning_piece)
                    elif thinking_active and (ch.content or ch.tool_call_chunks):
                        ui_bus.publish("thinking_done", text="".join(thinking_chunks))
                        thinking_active = False

                try:
                    if ctrl is None:
                        async for chunk in stream_iter:
                            await checkpoint_if_active()
                            _emit_chunk_thinking(chunk)
                            acc = chunk if acc is None else acc + chunk
                    else:
                        steer_task: Optional[asyncio.Task[Any]] = asyncio.create_task(ctrl.wait_for_steer())
                        try:
                            while True:
                                await checkpoint_if_active()
                                if ctrl.has_injected_messages():
                                    steered = True
                                    break
                                chunk_task = asyncio.create_task(anext(stream_iter))
                                try:
                                    done, _ = await asyncio.wait(
                                        {chunk_task, steer_task},
                                        return_when=asyncio.FIRST_COMPLETED,
                                    )
                                except BaseException:
                                    if not chunk_task.done():
                                        chunk_task.cancel()
                                        try:
                                            await chunk_task
                                        except BaseException:
                                            pass
                                    raise

                                if steer_task in done or ctrl.has_injected_messages():
                                    if not chunk_task.done():
                                        chunk_task.cancel()
                                        try:
                                            await chunk_task
                                        except BaseException:
                                            pass
                                    else:
                                        try:
                                            _ = chunk_task.result()
                                        except StopAsyncIteration:
                                            pass
                                    steered = True
                                    break

                                try:
                                    chunk = chunk_task.result()
                                except StopAsyncIteration:
                                    break
                                _emit_chunk_thinking(chunk)
                                acc = chunk if acc is None else acc + chunk
                        finally:
                            if steer_task is not None and not steer_task.done():
                                steer_task.cancel()
                                try:
                                    await steer_task
                                except BaseException:
                                    pass
                finally:
                    aclose = getattr(stream_iter, "aclose", None)
                    if aclose is not None:
                        try:
                            await aclose()
                        except Exception:
                            pass

                if ui_bus is not None and thinking_active:
                    ui_bus.publish("thinking_done", text="".join(thinking_chunks))

                if steered:
                    continue

                await checkpoint_if_active()
                if ctrl is not None and ctrl.has_injected_messages():
                    continue

                response = (
                    AIMessage(
                        content=acc.content,
                        tool_calls=list(acc.tool_calls or []),
                        additional_kwargs=dict(acc.additional_kwargs or {}),
                        response_metadata=dict(acc.response_metadata or {}),
                    )
                    if acc is not None
                    else AIMessage(content="")
                )
                return response, injected_humans

        async def agent_node(state: VelanState, config: RunnableConfig) -> dict[str, Any]:
            await checkpoint_if_active()
            window = select_recent_window(state["messages"], settings.max_history_messages)
            latest_user_text = ""
            for msg in reversed(window):
                if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
                    latest_user_text = msg.content
                    break

            if latest_user_text and semantic_store.is_available:
                facts, sem_hits = await asyncio.gather(
                    sqlite_store.search_facts("", limit=10),
                    semantic_store.query_memory(latest_user_text, n_results=3),
                )
            else:
                facts = await sqlite_store.search_facts("", limit=10)
                sem_hits = []
            sys_prompt = build_system_prompt(facts=facts, semantic_snippets=sem_hits)
            tid = str((config.get("configurable") or {}).get("thread_id", ""))
            response, injected_humans = await _run_llm_with_live_steer(sys_prompt, list(window), tid)
            return {"messages": [*injected_humans, response]}

        def route_after_agent(state: VelanState) -> Literal["safe_tools", "__end__"]:
            last = state["messages"][-1]
            if isinstance(last, AIMessage) and last.tool_calls:
                return "safe_tools"
            return "__end__"

        async def safe_tools_node(state: VelanState, config: RunnableConfig) -> dict[str, Any]:
            await checkpoint_if_active()
            last = state["messages"][-1]
            if not isinstance(last, AIMessage) or not last.tool_calls:
                return {"messages": []}

            decisions = []
            for tc in last.tool_calls:
                args = tc.get("args") or {}
                elem_label = ""
                if tc["name"] == "browser_interact" and args.get("element_id") is not None:
                    try:
                        elem_label = self.browser_manager.get_element_label(int(args["element_id"]))
                    except (TypeError, ValueError):
                        elem_label = ""
                elif tc["name"] == "screen_click":
                    if args.get("element_id") is not None:
                        try:
                            sc_el = get_cached_screen_element(int(args["element_id"]))
                            elem_label = sc_el.label if sc_el is not None else ""
                        except (TypeError, ValueError):
                            elem_label = ""
                    if not elem_label:
                        elem_label = str(args.get("label", ""))
                decisions.append(
                    (tc, evaluate_tool_call(tc["name"], args, settings, browser_element_label=elem_label))
                )

            confirm_prompts = [
                d.confirmation_prompt or f"Should I run {tc['name']}?"
                for tc, d in decisions
                if d.requires_confirmation and d.level != PermissionLevel.BLOCKED
            ]

            confirmed = True
            if confirm_prompts:
                combined_prompt = " ".join(dict.fromkeys(confirm_prompts))
                resume_val = interrupt(
                    {
                        "kind": "tool_confirmation",
                        "prompt": combined_prompt,
                        "tools": [
                            {"name": tc["name"], "args": tc.get("args") or {}, "reason": d.reason}
                            for tc, d in decisions
                            if d.requires_confirmation and d.level != PermissionLevel.BLOCKED
                        ],
                    }
                )
                confirmed = _parse_confirmation(resume_val)

            ctrl = get_current_controller()
            tid = str((config.get("configurable") or {}).get("thread_id", ""))
            total_calls = len(decisions)
            results_by_idx: list[Optional[ToolMessage]] = [None] * total_calls
            runnable_indices: list[int] = []

            for idx, (tc, decision) in enumerate(decisions):
                t_name = tc["name"]
                t_id = tc["id"]
                if decision.level == PermissionLevel.BLOCKED:
                    results_by_idx[idx] = ToolMessage(
                        content=f"Blocked: {decision.reason}",
                        tool_call_id=t_id,
                        name=t_name,
                    )
                elif decision.requires_confirmation and not confirmed:
                    results_by_idx[idx] = ToolMessage(
                        content="Action cancelled by the user.",
                        tool_call_id=t_id,
                        name=t_name,
                    )
                elif tool_map.get(t_name) is None:
                    results_by_idx[idx] = ToolMessage(
                        content=f"Unknown tool '{t_name}'.",
                        tool_call_id=t_id,
                        name=t_name,
                    )
                else:
                    runnable_indices.append(idx)

            # Group consecutive non-conflicting parallel-safe tools into concurrent batches
            chunks: list[tuple[bool, list[int]]] = []
            for idx in runnable_indices:
                tc, _ = decisions[idx]
                t_name = tc["name"]
                t_args = tc.get("args") or {}
                can_par = _is_parallel_safe_call(t_name, t_args)
                if chunks and chunks[-1][0] and can_par:
                    prev_names = {decisions[i][0]["name"] for i in chunks[-1][1]}
                    if not (
                        (t_name == "set_volume" and "get_volume" in prev_names)
                        or (t_name == "get_volume" and "set_volume" in prev_names)
                    ):
                        chunks[-1][1].append(idx)
                        continue
                chunks.append((can_par, [idx]))

            recorded_steps: dict[int, dict[str, Any]] = {}

            async def _execute_one(idx: int) -> None:
                tc, decision = decisions[idx]
                t_name = tc["name"]
                t_id = tc["id"]
                t_args = tc.get("args") or {}
                tool_obj = tool_map[t_name]
                ui_bus = get_current_ui_bus()
                if ui_bus is not None:
                    ui_bus.update_state(status="running_tool", detail=f"Running {t_name}...")
                    ui_bus.publish(
                        "action_start",
                        tool=t_name,
                        args=dict(t_args),
                        level=decision.level.value,
                    )
                try:
                    result = await tool_obj.ainvoke(t_args)
                    content = str(result)
                    if (
                        tid
                        and t_name not in {"save_routine", "list_routines", "delete_routine"}
                        and not decision.requires_confirmation
                        and not content.startswith(("Blocked:", "Could not ", "Tool '", "Failed "))
                    ):
                        recorded_steps[idx] = {"tool": t_name, "args": dict(t_args)}
                except (OperationStoppedError, asyncio.CancelledError):
                    raise
                except Exception as exc:
                    content = f"Tool '{t_name}' failed: {exc}"
                if ui_bus is not None:
                    ui_bus.publish(
                        "action_result",
                        tool=t_name,
                        result=content[:360],
                        ok=not content.startswith(("Blocked:", "Could not ", "Tool '", "Failed ")),
                    )
                results_by_idx[idx] = ToolMessage(content=content, tool_call_id=t_id, name=t_name)

            steered_mid_batch = False
            for can_par, chunk in chunks:
                await checkpoint_if_active()
                if steered_mid_batch or (ctrl is not None and ctrl.has_injected_messages()):
                    steered_mid_batch = True
                    for idx in chunk:
                        tc, _ = decisions[idx]
                        results_by_idx[idx] = ToolMessage(
                            content="Skipped remaining tool call due to new user message.",
                            tool_call_id=tc["id"],
                            name=tc["name"],
                        )
                    continue

                if can_par and len(chunk) > 1:
                    await asyncio.gather(*(_execute_one(idx) for idx in chunk))
                else:
                    await _execute_one(chunk[0])

                if ctrl is not None and ctrl.has_injected_messages():
                    steered_mid_batch = True

            if tid and recorded_steps:
                for idx in sorted(recorded_steps):
                    self._current_turn_steps.setdefault(tid, []).append(recorded_steps[idx])

            outputs: list[AnyMessage] = [msg for msg in results_by_idx if msg is not None]

            await checkpoint_if_active()
            if ctrl is not None and ctrl.has_injected_messages():
                for txt in ctrl.drain_injected_messages():
                    if tid:
                        await sqlite_store.log_turn(tid, "user", txt)
                    outputs.append(HumanMessage(content=txt))
            return {"messages": outputs}

        graph = StateGraph(VelanState)
        graph.add_node("agent", agent_node)
        graph.add_node("safe_tools", safe_tools_node)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", route_after_agent, {"safe_tools": "safe_tools", "__end__": END})
        graph.add_edge("safe_tools", "agent")
        return graph

    @staticmethod
    def _extract_reply(result: dict[str, Any]) -> tuple[str, Optional[dict[str, Any]]]:
        interrupts = result.get("__interrupt__")
        if interrupts:
            first = interrupts[0]
            payload = getattr(first, "value", first)
            if isinstance(payload, dict):
                return str(payload.get("prompt", "Please confirm this action.")), payload
            return str(payload), {"prompt": str(payload)}

        messages = result.get("messages") or []
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and isinstance(msg.content, str) and msg.content.strip():
                return msg.content.strip(), None
        return "Done.", None

    async def _try_whatsapp_pending_choice(
        self,
        text: str,
        tid: str,
    ) -> Optional[str]:
        """Resolve a pending WhatsApp top-2 contact selection directly without LLM delay."""
        if not self.whatsapp_manager.has_pending():
            return None
        kind, cand = self.whatsapp_manager.resolve_user_choice(text)
        if kind == "selected" and cand is not None:
            reply = await self.whatsapp_manager.complete_pending_choice(cand)
            await self.sqlite_store.log_turn(tid, "user", text)
            await self.sqlite_store.log_turn(tid, "assistant", reply)
            return reply
        if kind == "cancel":
            self.whatsapp_manager.clear()
            reply = "Cancelled the WhatsApp message."
            await self.sqlite_store.log_turn(tid, "user", text)
            await self.sqlite_store.log_turn(tid, "assistant", reply)
            return reply
        # Unrelated new request -> clear stale pending selection and continue normally
        self.whatsapp_manager.clear()
        return None

    async def handle_user_input(
        self,
        text: str,
        thread_id: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]]]:
        """Run a user turn (with zero-LLM fast path when safe) and return (reply, pending_interrupt)."""
        await self.initialize()
        assert self._graph is not None

        tid = thread_id or self.settings.default_thread_id
        wa_reply = await self._try_whatsapp_pending_choice(text, tid)
        if wa_reply is not None:
            return wa_reply, None

        fast_reply = await try_fast_path(
            text,
            self.tool_map,
            self.settings,
            sqlite_store=self.sqlite_store,
            last_turn_steps=self._last_successful_steps.get(tid),
            whatsapp_manager=self.whatsapp_manager,
        )
        if fast_reply is not None:
            await self.sqlite_store.log_turn(tid, "user", text)
            await self.sqlite_store.log_turn(tid, "assistant", fast_reply)
            return fast_reply, None

        self._current_turn_steps[tid] = []
        config = {"configurable": {"thread_id": tid}, "recursion_limit": 36}
        user_log_task = asyncio.create_task(self.sqlite_store.log_turn(tid, "user", text))
        try:
            result = await self._graph.ainvoke(
                {"messages": [HumanMessage(content=text)]},
                config=config,
            )
        finally:
            await user_log_task
        reply, pending = self._extract_reply(result)
        if pending is None:
            if self._current_turn_steps.get(tid):
                self._last_successful_steps[tid] = list(self._current_turn_steps[tid])
            await self.sqlite_store.log_turn(tid, "assistant", reply)
        return reply, pending

    async def stream_user_input(
        self,
        text: str,
        sentence_queue: asyncio.Queue[Optional[str]],
        thread_id: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]], bool]:
        """Stream LLM sentences directly into sentence_queue for overlapping TTS playback.

        Returns (full_reply, pending_interrupt_or_None, streamed_sentences_flag).
        """
        await self.initialize()
        assert self._graph is not None

        sentinel_sent = False
        tid = thread_id or self.settings.default_thread_id
        try:
            await checkpoint_if_active()
            wa_reply = await self._try_whatsapp_pending_choice(text, tid)
            if wa_reply is not None:
                emit_ui_event("action_start", tool="whatsapp", args={"choice": text}, level="moderate")
                emit_ui_event("action_result", tool="whatsapp", result=wa_reply[:360], ok=True)
                emit_ui_event("assistant_message", text=wa_reply)
                await sentence_queue.put(wa_reply)
                await sentence_queue.put(None)
                sentinel_sent = True
                return wa_reply, None, True

            fast_reply = await try_fast_path(
                text,
                self.tool_map,
                self.settings,
                sqlite_store=self.sqlite_store,
                last_turn_steps=self._last_successful_steps.get(tid),
                whatsapp_manager=self.whatsapp_manager,
            )
            if fast_reply is not None:
                await checkpoint_if_active()
                emit_ui_event("action_start", tool="fast_path", args={"query": text}, level="safe")
                emit_ui_event("action_result", tool="fast_path", result=fast_reply[:360], ok=True)
                emit_ui_event("assistant_message", text=fast_reply)
                await self.sqlite_store.log_turn(tid, "user", text)
                await self.sqlite_store.log_turn(tid, "assistant", fast_reply)
                await sentence_queue.put(fast_reply)
                await sentence_queue.put(None)
                sentinel_sent = True
                return fast_reply, None, True

            self._current_turn_steps[tid] = []
            config = {"configurable": {"thread_id": tid}, "recursion_limit": 36}
            user_log_task = asyncio.create_task(self.sqlite_store.log_turn(tid, "user", text))

            ctrl = get_current_controller()
            seen_gen = ctrl.steer_generation if ctrl is not None else 0
            pending_inputs: list[HumanMessage] = [HumanMessage(content=text)]
            streamed_any = False
            reply = ""
            pending: Optional[dict[str, Any]] = None

            while True:
                buffer = ""
                last_values: dict[str, Any] = {}

                async for mode, data in self._graph.astream(
                    {"messages": pending_inputs},
                    config=config,
                    stream_mode=["messages", "values"],
                ):
                    await checkpoint_if_active()
                    if ctrl is not None and ctrl.steer_generation != seen_gen:
                        seen_gen = ctrl.steer_generation
                        buffer = ""
                    if mode == "values":
                        last_values = data
                        continue

                    chunk, meta = data
                    if meta.get("langgraph_node") != "agent" or not isinstance(chunk, AIMessageChunk):
                        continue
                    if chunk.tool_call_chunks:
                        buffer = ""
                        continue
                    piece = chunk.content if isinstance(chunk.content, str) else ""
                    if not piece:
                        continue

                    ui_bus = get_current_ui_bus()
                    if ui_bus is not None:
                        ui_bus.update_state(status="speaking", detail="Responding...")
                        ui_bus.publish("answer_delta", delta=piece)

                    buffer += piece
                    parts = _SENTENCE_SPLIT_RE.split(buffer)
                    if len(parts) > 1:
                        for sent in parts[:-1]:
                            sent_clean = sent.strip()
                            if sent_clean:
                                await checkpoint_if_active()
                                if ctrl is not None and ctrl.has_injected_messages():
                                    buffer = ""
                                    break
                                await sentence_queue.put(sent_clean)
                                streamed_any = True
                        else:
                            buffer = parts[-1]

                await checkpoint_if_active()
                await user_log_task
                reply, pending = self._extract_reply(last_values)
                if pending is None and ctrl is not None and ctrl.has_injected_messages():
                    extra_texts = ctrl.drain_injected_messages()
                    for et in extra_texts:
                        await self.sqlite_store.log_turn(tid, "user", et)
                    pending_inputs = [HumanMessage(content=et) for et in extra_texts]
                    seen_gen = ctrl.steer_generation
                    continue

                if pending is None:
                    if self._current_turn_steps.get(tid):
                        self._last_successful_steps[tid] = list(self._current_turn_steps[tid])
                    emit_ui_event("assistant_message", text=reply)
                    leftover = buffer.strip()
                    if leftover:
                        await sentence_queue.put(leftover)
                        streamed_any = True
                    elif not streamed_any and reply:
                        await sentence_queue.put(reply)
                        streamed_any = True
                    await self.sqlite_store.log_turn(tid, "assistant", reply)
                break

            await sentence_queue.put(None)
            sentinel_sent = True
            return reply, pending, streamed_any
        finally:
            if not sentinel_sent:
                sentence_queue.put_nowait(None)

    async def cleanup_stopped_turn(self, thread_id: Optional[str] = None) -> None:
        """Repair LangGraph checkpoint state if an operation was stopped mid-turn."""
        if self._graph is None:
            return
        tid = thread_id or self.settings.default_thread_id
        config = {"configurable": {"thread_id": tid}}
        try:
            state = await self._graph.aget_state(config)
        except Exception as exc:
            logger.debug("Unable to inspect graph state during stop cleanup: %s", exc)
            return

        values = state.values or {}
        messages = values.get("messages") or []
        updates: list[AnyMessage] = []
        if messages:
            last = messages[-1]
            if isinstance(last, AIMessage) and last.tool_calls:
                for tc in last.tool_calls:
                    updates.append(
                        ToolMessage(
                            content="Action stopped by the user.",
                            tool_call_id=tc["id"],
                            name=tc["name"],
                        )
                    )
        if updates or state.next:
            updates.append(AIMessage(content="Stopped."))
            await self._graph.aupdate_state(config, {"messages": updates}, as_node="agent")
        await self.sqlite_store.log_turn(tid, "assistant", "Stopped.")

    async def resume_confirmation(
        self,
        approved: bool | str,
        thread_id: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]]]:
        """Resume an interrupted graph turn with user confirmation or cancellation."""
        await self.initialize()
        assert self._graph is not None
        await checkpoint_if_active()

        tid = thread_id or self.settings.default_thread_id
        config = {"configurable": {"thread_id": tid}, "recursion_limit": 36}

        result = await self._graph.ainvoke(Command(resume=approved), config=config)
        await checkpoint_if_active()
        reply, pending = self._extract_reply(result)
        if pending is None:
            emit_ui_event("assistant_message", text=reply)
            await self.sqlite_store.log_turn(tid, "assistant", reply)
        return reply, pending
