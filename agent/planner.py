"""Mock (and live) planner: choose the next tool from the task and observations.

This is not a single hardcoded pipeline. Different goals produce different
tool sequences, and each step looks at tools already completed.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from agent.prompts import AGENT_SYSTEM_PROMPT
from agent.state import AgentState
from src.config import DEFAULT_DAILY_CAPACITY, LLM_MODEL_DEFAULT
from src.llm.client import LLMSettings
from tools import ALL_TOOLS

LEAD_RE = re.compile(r"LD-\d{4}", re.I)
LIMIT_RE = re.compile(r"\b(\d{1,3})\b")


def last_user_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage) or getattr(message, "type", None) == "human":
            return str(message.content)
    return ""


def classify_goal(text: str) -> str:
    lower = text.lower()
    if any(token in lower for token in ("priorit", "top 10", "10 leads", "today's sales", "daily queue", "sales team can contact")):
        return "prioritize"
    if any(token in lower for token in ("outreach", "draft", "email", "prepare ld-", "prepare lead")):
        return "outreach"
    if "why" in lower:
        return "explain"
    return "analyze"


def extract_lead_id(text: str, state: AgentState) -> str | None:
    match = LEAD_RE.search(text)
    if match:
        return match.group(0).upper().replace("LD", "LD")
    current = state.get("current_lead_id")
    return current


def extract_limit(text: str) -> int:
    if "10" in text:
        return 10
    numbers = [int(value) for value in LIMIT_RE.findall(text)]
    for value in numbers:
        if 1 <= value <= 50:
            return value
    return DEFAULT_DAILY_CAPACITY


def _norm_id(value: str) -> str:
    match = LEAD_RE.search(value.upper())
    return match.group(0) if match else value.upper()


def tool_history(messages: list[BaseMessage]) -> list[tuple[str, dict[str, Any], Any]]:
    """Return (tool_name, args, parsed result) in order."""
    pending: dict[str, tuple[str, dict[str, Any]]] = {}
    history: list[tuple[str, dict[str, Any], Any]] = []
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                name = call["name"] if isinstance(call, dict) else call.get("name")
                args = call["args"] if isinstance(call, dict) else call.get("args") or {}
                call_id = call["id"] if isinstance(call, dict) else call.get("id")
                pending[str(call_id)] = (str(name), dict(args))
        elif isinstance(message, ToolMessage) or getattr(message, "type", None) == "tool":
            parsed: Any = message.content
            try:
                parsed = json.loads(str(message.content))
            except (json.JSONDecodeError, TypeError):
                parsed = message.content
            meta = pending.get(getattr(message, "tool_call_id", ""))
            name = getattr(message, "name", None) or (meta[0] if meta else "unknown")
            args = meta[1] if meta else {}
            history.append((name, args, parsed))
    return history


def _call(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args,
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "tool_call",
            }
        ],
    )


def _final(text: str) -> AIMessage:
    return AIMessage(content=text)


def _has_error(result: Any) -> bool:
    return isinstance(result, dict) and "error" in result


def mock_plan(state: AgentState) -> AIMessage:
    messages = list(state.get("messages") or [])
    user = last_user_text(messages)
    goal = classify_goal(user)
    lead_id = extract_lead_id(user, state)
    if lead_id:
        lead_id = _norm_id(lead_id)
    history = tool_history(messages)
    done = [name for name, _args, _result in history]
    results_by_tool = {name: result for name, _args, result in history}

    if history and _has_error(history[-1][2]):
        err = history[-1][2]
        return _final(
            f"I could not complete the task. {err.get('error')}. "
            "I will not invent a substitute lead."
        )

    if goal == "prioritize":
        return _plan_prioritize(user, done, results_by_tool, history)
    if goal == "outreach":
        return _plan_single(lead_id, done, results_by_tool, include_outreach=True, record=True)
    if goal == "explain":
        return _plan_single(lead_id, done, results_by_tool, include_outreach=False, record=False, stop_after="explain_lead")
    return _plan_single(lead_id, done, results_by_tool, include_outreach=False, record=False, stop_after="recommend_action")


def _plan_prioritize(user: str, done: list[str], results_by_tool: dict[str, Any], history: list) -> AIMessage:
    limit = extract_limit(user)
    if "rank_top_leads" not in done:
        return _call("rank_top_leads", {"limit": limit})
    ranked = (results_by_tool.get("rank_top_leads") or {}).get("leads") or []
    recommended_ids = {
        args.get("lead_id")
        for name, args, result in history
        if name == "recommend_action" and not _has_error(result)
    }
    for row in ranked:
        lead_id = row.get("lead_id")
        if lead_id and lead_id not in recommended_ids:
            return _call("recommend_action", {"lead_id": lead_id})
    lines = ["Today's sales priorities (deterministic Module 3 rank, then Module 4 actions on the shortlist only):"]
    recs = {
        args.get("lead_id"): result
        for name, args, result in history
        if name == "recommend_action"
    }
    for index, row in enumerate(ranked, start=1):
        rec = recs.get(row.get("lead_id")) or {}
        action = rec.get("recommended_action", "unavailable")
        lines.append(
            f"{index}. {row.get('lead_id')} {row.get('company_name')} "
            f"priority={row.get('priority_score')} ({row.get('priority_category')}) "
            f"P(convert)={row.get('conversion_probability')} → {action}"
        )
    lines.append(
        "FACTS/MODEL OUTPUTS above come from tools. I did not rerank with an LLM "
        "and did not draft outreach for the full CRM."
    )
    return _final("\n".join(lines))


def _plan_single(
    lead_id: str | None,
    done: list[str],
    results_by_tool: dict[str, Any],
    *,
    include_outreach: bool,
    record: bool,
    stop_after: str | None = None,
) -> AIMessage:
    if not lead_id:
        return _final("I need a lead_id such as LD-0027. I will not invent one.")

    sequence = ["get_lead", "predict_conversion", "calculate_priority", "explain_lead", "recommend_action"]
    if include_outreach:
        sequence.append("generate_outreach")
    if record:
        sequence.append("record_agent_recommendation")
    if stop_after:
        if stop_after in sequence:
            sequence = sequence[: sequence.index(stop_after) + 1]

    for name in sequence:
        if name not in done:
            if name == "record_agent_recommendation":
                rec = results_by_tool.get("recommend_action") or {}
                expl = results_by_tool.get("explain_lead") or {}
                mail = results_by_tool.get("generate_outreach") or {}
                return _call(
                    "record_agent_recommendation",
                    {
                        "lead_id": lead_id,
                        "recommended_action": rec.get("recommended_action", "Follow Up"),
                        "explanation_summary": expl.get("summary", ""),
                        "outreach_message": mail.get("message", ""),
                    },
                )
            return _call(name, {"lead_id": lead_id})

    prediction = results_by_tool.get("predict_conversion") or {}
    priority = results_by_tool.get("calculate_priority") or {}
    explanation = results_by_tool.get("explain_lead") or {}
    recommendation = results_by_tool.get("recommend_action") or {}
    outreach = results_by_tool.get("generate_outreach") or {}
    record_result = results_by_tool.get("record_agent_recommendation") or {}

    parts = [
        f"Lead {lead_id}",
        f"MODEL OUTPUT conversion_probability={prediction.get('probability')} "
        f"({prediction.get('model_name')})",
        f"MODEL OUTPUT priority_score={priority.get('priority_score')} "
        f"category={priority.get('priority_category')}",
    ]
    if explanation:
        parts.append(f"Explanation: {explanation.get('summary')}")
    if recommendation:
        parts.append(
            f"AGENT DECISION recommended_action={recommendation.get('recommended_action')} "
            f"({recommendation.get('rationale', '')})"
        )
    if outreach:
        parts.append(f"Outreach subject: {outreach.get('subject')}")
    if record_result:
        parts.append(f"Record status: {record_result.get('status')}")
    parts.append("I used tools for facts and scores; I did not invent CRM fields or override the models.")
    return _final("\n".join(parts))


def live_plan(state: AgentState) -> AIMessage:
    from langchain_openai import ChatOpenAI

    settings = LLMSettings.from_env()
    if not settings.api_key:
        raise RuntimeError("LLM_MODE=live requires OPENAI_API_KEY for the agent planner.")
    model = ChatOpenAI(
        model=settings.model or LLM_MODEL_DEFAULT,
        temperature=0.2,
        api_key=settings.api_key,
    )
    bound = model.bind_tools(ALL_TOOLS)
    messages = [SystemMessage(content=AGENT_SYSTEM_PROMPT), *list(state.get("messages") or [])]
    response = bound.invoke(messages)
    return response


def plan(state: AgentState, force_mock: bool = False) -> AIMessage:
    settings = LLMSettings.from_env()
    if force_mock or settings.mode in {"mock", "test"}:
        return mock_plan(state)
    return live_plan(state)
