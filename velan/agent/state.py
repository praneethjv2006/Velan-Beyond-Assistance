"""LangGraph state definition for Velan."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class VelanState(TypedDict):
    """Persistent conversation state stored in LangGraph's SQLite checkpointer."""

    messages: Annotated[list[AnyMessage], add_messages]
