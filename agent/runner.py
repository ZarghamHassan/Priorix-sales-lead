"""CLI demonstration of the LangGraph AI Sales Agent."""

from __future__ import annotations

import argparse
import json
import uuid
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agent.graph import compile_sales_agent
from agent.planner import classify_goal
from src.llm.client import LLMSettings


DEMO_TASKS = {
    "analyze": "Analyze lead LD-0027 and tell me what the salesperson should do next.",
    "prioritize": "Your sales team can contact only 10 leads today. Prepare today's sales priorities.",
    "outreach": "Prepare lead LD-0013 for salesperson outreach.",
}


def _print_verbose_event(event: dict[str, Any]) -> None:
    for node, update in event.items():
        print(f"\n--- node: {node} ---")
        if not isinstance(update, dict):
            print(update)
            continue
        traces = update.get("execution_trace") or []
        for item in traces:
            print(
                f"TOOL CALLED: {item.get('tool')} "
                f"({item.get('purpose')}) status={item.get('status')}"
            )
        messages = update.get("messages") or []
        for message in messages:
            kind = getattr(message, "type", type(message).__name__)
            tool_calls = getattr(message, "tool_calls", None)
            if tool_calls:
                print("AGENT DECISION: call tools")
                for call in tool_calls:
                    name = call["name"] if isinstance(call, dict) else call.get("name")
                    args = call["args"] if isinstance(call, dict) else call.get("args")
                    print(f"  → {name} {args}")
            elif kind in {"tool", "ToolMessage"}:
                print(f"TOOL RESULT ({getattr(message, 'name', '')}):")
                content = getattr(message, "content", "")
                preview = content if len(str(content)) < 500 else str(content)[:500] + "..."
                print(f"  {preview}")
            elif getattr(message, "content", None):
                print("FINAL / AGENT MESSAGE:")
                print(message.content)


def _interrupts(graph, config: dict) -> list:
    snapshot = graph.get_state(config)
    values = getattr(snapshot, "interrupts", None) or ()
    return list(values)


def run_task(
    task: str,
    *,
    verbose: bool = False,
    thread_id: str | None = None,
    decision: str | None = None,
    force_mock: bool = True,
) -> dict[str, Any]:
    graph = compile_sales_agent(force_mock=force_mock)
    config = {"configurable": {"thread_id": thread_id or uuid.uuid4().hex, "force_mock": force_mock}}
    payload: dict[str, Any] = {
        "messages": [HumanMessage(content=task)],
        "tool_results": [],
        "execution_trace": [],
    }

    if verbose:
        print("USER TASK")
        print(task)
        print(f"GOAL CLASSIFICATION: {classify_goal(task)}")
        for event in graph.stream(payload, config, stream_mode="updates"):
            _print_verbose_event(event)
        result = graph.get_state(config).values
    else:
        result = graph.invoke(payload, config)

    pending = _interrupts(graph, config)
    if pending:
        approval = pending[0].value if hasattr(pending[0], "value") else pending[0]
        print("\n=== HUMAN APPROVAL REQUIRED ===")
        print(json.dumps(approval, indent=2, default=str))
        choice = (decision or "").strip().upper()
        if not choice:
            choice = input("APPROVE / EDIT / CANCEL: ").strip().upper() or "CANCEL"
        if verbose:
            print(f"HUMAN DECISION: {choice}")
        result = graph.invoke(Command(resume=choice), config)
        if verbose:
            print("Resumed after approval boundary.")

    state = result if isinstance(result, dict) else graph.get_state(config).values
    return {
        "execution_summary": state.get("execution_summary"),
        "execution_trace": state.get("execution_trace") or [],
        "current_lead_id": state.get("current_lead_id"),
        "final_recommendation": state.get("final_recommendation"),
        "tool_count": len(state.get("tool_results") or []),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Sales Agent (LangGraph)")
    parser.add_argument("--task", help="Free-text sales objective")
    parser.add_argument("--lead", help="Shorthand: prepare this lead for outreach")
    parser.add_argument("--demo", choices=sorted(DEMO_TASKS), help="Built-in classroom scenario")
    parser.add_argument("--verbose", action="store_true", help="Print the agentic loop")
    parser.add_argument("--decision", choices=("APPROVE", "CANCEL", "EDIT"), help="Resume approval")
    parser.add_argument("--thread-id", dest="thread_id")
    args = parser.parse_args()

    settings = LLMSettings.from_env()
    force_mock = settings.mode in {"mock", "test"}
    print(f"LLM_MODE={settings.mode} (agent planner mock={force_mock})")

    if args.lead:
        task = f"Prepare lead {args.lead} for salesperson outreach."
    elif args.demo:
        task = DEMO_TASKS[args.demo]
    elif args.task:
        task = args.task
    else:
        task = DEMO_TASKS["analyze"]

    report = run_task(
        task,
        verbose=args.verbose,
        thread_id=args.thread_id,
        decision=args.decision,
        force_mock=force_mock,
    )
    print("\n=== EXECUTION TRACE ===")
    print(json.dumps(report["execution_trace"], indent=2))
    print("\n=== FINAL RESULT ===")
    print(report.get("execution_summary") or report.get("final_recommendation"))
    _ = DEFAULT_DAILY_CAPACITY


if __name__ == "__main__":
    main()
