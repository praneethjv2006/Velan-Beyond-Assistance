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
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from velan.agent.fast_path import try_fast_path
from velan.agent.prompts import build_system_prompt
from velan.agent.state import VelanState
from velan.config import VelanSettings
from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore
from velan.tools.registry import build_tool_bundle, select_tools_for_messages
from velan.tools.safety import PermissionLevel, evaluate_tool_call

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])(?:\s+|$)|\n+")


def select_recent_window(messages: list[AnyMessage], max_messages: int) -> list[AnyMessage]:
    """Return a recent slice of messages starting cleanly at a HumanMessage boundary."""
    if len(messages) <= max_messages:
        return list(messages)
    window = list(messages[-max_messages:])
    for idx, msg in enumerate(window):
        if isinstance(msg, HumanMessage):
            return window[idx:]
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            return list(messages[idx:])
    return window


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
        self.tool_map = {t.name: t for t in self.tools}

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
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        self._bound_cache: dict[frozenset[str], Any] = {}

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
        """Pre-load the Ollama model in RAM with exact runtime options so first turn is <0.3s TTFT."""
        try:
            await self.llm.ainvoke([HumanMessage(content="Reply with OK.")])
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
        llm = self.llm
        bound_cache = self._bound_cache

        async def agent_node(state: VelanState) -> dict[str, Any]:
            window = select_recent_window(state["messages"], settings.max_history_messages)
            latest_user_text = ""
            for msg in reversed(window):
                if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
                    latest_user_text = msg.content
                    break

            facts = await sqlite_store.search_facts("", limit=10)
            sem_hits = (
                await semantic_store.query_memory(latest_user_text, n_results=3)
                if latest_user_text and semantic_store.is_available
                else []
            )
            sys_prompt = build_system_prompt(facts=facts, semantic_snippets=sem_hits)
            scoped_tools = select_tools_for_messages(window, tools)
            if not scoped_tools:
                runner = llm
            else:
                key = frozenset(t.name for t in scoped_tools)
                runner = bound_cache.get(key)
                if runner is None:
                    runner = llm.bind_tools(scoped_tools)
                    bound_cache[key] = runner
            response = await runner.ainvoke([SystemMessage(content=sys_prompt), *window])
            return {"messages": [response]}

        def route_after_agent(state: VelanState) -> Literal["safe_tools", "__end__"]:
            last = state["messages"][-1]
            if isinstance(last, AIMessage) and last.tool_calls:
                return "safe_tools"
            return "__end__"

        async def safe_tools_node(state: VelanState) -> dict[str, Any]:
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

            outputs: list[ToolMessage] = []
            for tc, decision in decisions:
                t_name = tc["name"]
                t_id = tc["id"]
                t_args = tc.get("args") or {}

                if decision.level == PermissionLevel.BLOCKED:
                    outputs.append(
                        ToolMessage(
                            content=f"Blocked: {decision.reason}",
                            tool_call_id=t_id,
                            name=t_name,
                        )
                    )
                    continue

                if decision.requires_confirmation and not confirmed:
                    outputs.append(
                        ToolMessage(
                            content="Action cancelled by the user.",
                            tool_call_id=t_id,
                            name=t_name,
                        )
                    )
                    continue

                tool_obj = tool_map.get(t_name)
                if tool_obj is None:
                    outputs.append(
                        ToolMessage(
                            content=f"Unknown tool '{t_name}'.",
                            tool_call_id=t_id,
                            name=t_name,
                        )
                    )
                    continue

                try:
                    result = await tool_obj.ainvoke(t_args)
                    content = str(result)
                except Exception as exc:
                    content = f"Tool '{t_name}' failed: {exc}"

                outputs.append(ToolMessage(content=content, tool_call_id=t_id, name=t_name))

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

    async def handle_user_input(
        self,
        text: str,
        thread_id: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]]]:
        """Run a user turn (with zero-LLM fast path when safe) and return (reply, pending_interrupt)."""
        await self.initialize()
        assert self._graph is not None

        tid = thread_id or self.settings.default_thread_id
        fast_reply = await try_fast_path(text, self.tool_map, self.settings)
        if fast_reply is not None:
            await self.sqlite_store.log_turn(tid, "user", text)
            await self.sqlite_store.log_turn(tid, "assistant", fast_reply)
            return fast_reply, None

        config = {"configurable": {"thread_id": tid}, "recursion_limit": 36}
        await self.sqlite_store.log_turn(tid, "user", text)

        result = await self._graph.ainvoke(
            {"messages": [HumanMessage(content=text)]},
            config=config,
        )
        reply, pending = self._extract_reply(result)
        if pending is None:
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

        tid = thread_id or self.settings.default_thread_id
        fast_reply = await try_fast_path(text, self.tool_map, self.settings)
        if fast_reply is not None:
            await self.sqlite_store.log_turn(tid, "user", text)
            await self.sqlite_store.log_turn(tid, "assistant", fast_reply)
            await sentence_queue.put(fast_reply)
            await sentence_queue.put(None)
            return fast_reply, None, True

        config = {"configurable": {"thread_id": tid}, "recursion_limit": 36}
        await self.sqlite_store.log_turn(tid, "user", text)

        buffer = ""
        streamed_any = False
        last_values: dict[str, Any] = {}

        async for mode, data in self._graph.astream(
            {"messages": [HumanMessage(content=text)]},
            config=config,
            stream_mode=["messages", "values"],
        ):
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

            buffer += piece
            parts = _SENTENCE_SPLIT_RE.split(buffer)
            if len(parts) > 1:
                for sent in parts[:-1]:
                    sent_clean = sent.strip()
                    if sent_clean:
                        await sentence_queue.put(sent_clean)
                        streamed_any = True
                buffer = parts[-1]

        reply, pending = self._extract_reply(last_values)
        if pending is None:
            leftover = buffer.strip()
            if leftover:
                await sentence_queue.put(leftover)
                streamed_any = True
            elif not streamed_any and reply:
                await sentence_queue.put(reply)
                streamed_any = True
            await self.sqlite_store.log_turn(tid, "assistant", reply)

        await sentence_queue.put(None)
        return reply, pending, streamed_any

    async def resume_confirmation(
        self,
        approved: bool | str,
        thread_id: Optional[str] = None,
    ) -> tuple[str, Optional[dict[str, Any]]]:
        """Resume an interrupted graph turn with user confirmation or cancellation."""
        await self.initialize()
        assert self._graph is not None

        tid = thread_id or self.settings.default_thread_id
        config = {"configurable": {"thread_id": tid}, "recursion_limit": 36}

        result = await self._graph.ainvoke(Command(resume=approved), config=config)
        reply, pending = self._extract_reply(result)
        if pending is None:
            await self.sqlite_store.log_turn(tid, "assistant", reply)
        return reply, pending
