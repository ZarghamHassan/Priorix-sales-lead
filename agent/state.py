"""Serializable LangGraph state for the AI Sales Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Any, NotRequired

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    current_lead_id: NotRequired[str | None]
    tool_results: Annotated[list[dict[str, Any]], operator.add]
    execution_trace: Annotated[list[dict[str, Any]], operator.add]
    final_recommendation: NotRequired[dict[str, Any] | None]
    execution_summary: NotRequired[str]
