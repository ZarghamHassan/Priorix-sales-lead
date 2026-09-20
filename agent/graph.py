"""LangGraph StateGraph for the AI Sales Agent."""

from __future__ import annotations

import json
from typing import Any, Literal

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.config import get_config
from langgraph.graph import END, START, StateGraph

from agent.planner import plan
from agent.state import AgentState
from tools import TOOL_BY_NAME, TOOL_PURPOSE

MAX_TOOL_ROUNDS = 24


def _json(payload: Any) -> str:
    return json.dumps(payload, default=str)


def agent_node(state: AgentState, force_mock: bool = True) -> dict[str, Any]:
    rounds = len(state.get("execution_trace") or [])
    if rounds >= MAX_TOOL_ROUNDS:
        message = AIMessage(content="Stopped after the tool-call budget. Review the trace.")
        return {
            "messages": [message],
            "execution_summary": message.content,
            "final_recommendation": {"status": "stopped"},
        }
    message = plan(state, force_mock=force_mock)
    updates: dict[str, Any] = {"messages": [message]}
    if not getattr(message, "tool_calls", None):
        updates["execution_summary"] = str(message.content)
        updates["final_recommendation"] = {
            "summary": str(message.content),
            "lead_id": state.get("current_lead_id"),
        }
    return updates


def route_agent(state: AgentState) -> Literal["tools", "end"]:
    messages = state.get("messages") or []
    if not messages:
        return "end"
    last = messages[-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "end"


def tools_node(state: AgentState) -> dict[str, Any]:
    last = (state.get("messages") or [])[-1]
    if not isinstance(last, AIMessage) or not last.tool_calls:
        return {}

    outputs: list[ToolMessage] = []
    results: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    current_lead = state.get("current_lead_id")
    base = len(state.get("execution_trace") or [])

    for offset, call in enumerate(last.tool_calls, start=1):
        name = str(call["name"] if isinstance(call, dict) else call.get("name"))
        args = dict(call["args"] if isinstance(call, dict) else call.get("args") or {})
        call_id = str(call["id"] if isinstance(call, dict) else call.get("id"))
        tool = TOOL_BY_NAME.get(name)
        if tool is None:
            payload: Any = {"error": f"Unknown tool {name}"}
            status = "error"
        else:
            payload = tool.invoke(args)
            status = "error" if isinstance(payload, dict) and "error" in payload else "completed"
        if args.get("lead_id"):
            current_lead = str(args["lead_id"])
        outputs.append(ToolMessage(content=_json(payload), tool_call_id=call_id, name=name))
        results.append({"tool": name, "result": payload, "args": args})
        traces.append(
            {
                "step": base + offset,
                "tool": name,
                "purpose": TOOL_PURPOSE.get(name, ""),
                "status": status,
            }
        )

    updates: dict[str, Any] = {
        "messages": outputs,
        "tool_results": results,
        "execution_trace": traces,
    }
    if current_lead:
        updates["current_lead_id"] = current_lead
    return updates


def compile_sales_agent(*, checkpointer: MemorySaver | None = None, force_mock: bool = True):
    """Compile the tool-calling sales agent graph."""

    def _agent(state: AgentState) -> dict[str, Any]:
        config = get_config()
        configurable = dict(config.get("configurable") or {})
        mock = bool(configurable.get("force_mock", force_mock))
        return agent_node(state, force_mock=mock)

    builder = StateGraph(AgentState)
    builder.add_node("agent", _agent)
    builder.add_node("tools", tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_agent, {"tools": "tools", "end": END})
    builder.add_edge("tools", "agent")
    saver = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=saver)
