"""Dashboard-facing agent helpers. Orchestration stays in LangGraph."""

from __future__ import annotations

import uuid
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from agent.graph import compile_sales_agent
from src.llm.client import LLMSettings


def new_thread_id() -> str:
    return uuid.uuid4().hex


def build_graph(*, force_mock: bool | None = None):
    settings = LLMSettings.from_env()
    mock = settings.mode in {"mock", "test"} if force_mock is None else force_mock
    return compile_sales_agent(checkpointer=MemorySaver(), force_mock=mock), mock


def _config(thread_id: str, force_mock: bool) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id, "force_mock": force_mock}}


def _interrupt_payload(graph, config: dict[str, Any]) -> dict[str, Any] | None:
    snapshot = graph.get_state(config)
    pending = list(getattr(snapshot, "interrupts", None) or ())
    if not pending:
        return None
    payload = pending[0].value if hasattr(pending[0], "value") else pending[0]
    if isinstance(payload, tuple):
        payload = payload[0] if payload else {}
    return payload if isinstance(payload, dict) else {"raw": payload}


def snapshot_report(graph, thread_id: str, force_mock: bool) -> dict[str, Any]:
    config = _config(thread_id, force_mock)
    snapshot = graph.get_state(config)
    values = snapshot.values or {}
    return {
        "execution_summary": values.get("execution_summary"),
        "execution_trace": list(values.get("execution_trace") or []),
        "current_lead_id": values.get("current_lead_id"),
        "final_recommendation": values.get("final_recommendation"),
        "tool_results": list(values.get("tool_results") or []),
        "pending_approval": _interrupt_payload(graph, config),
        "thread_id": thread_id,
    }


def start_agent_task(graph, task: str, *, thread_id: str, force_mock: bool) -> dict[str, Any]:
    config = _config(thread_id, force_mock)
    graph.invoke(
        {
            "messages": [HumanMessage(content=task)],
            "tool_results": [],
            "execution_trace": [],
        },
        config,
    )
    return snapshot_report(graph, thread_id, force_mock)


def resume_agent_task(
    graph,
    *,
    thread_id: str,
    force_mock: bool,
    decision: str,
    edits: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = _config(thread_id, force_mock)
    action = decision.strip().upper()
    payload: Any = action
    if action == "EDIT":
        payload = {"decision": "EDIT", "edits": edits or {}}
    graph.invoke(Command(resume=payload), config)
    return snapshot_report(graph, thread_id, force_mock)
