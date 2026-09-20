"""Module 5 LangGraph agent tests. Mock planner only — no network."""

from __future__ import annotations

import unittest
import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from agent.graph import compile_sales_agent
from agent.planner import classify_goal
from database.database import get_lead_insights
from tools import ALL_TOOLS
from tools.crm_tools import get_lead
from tools.prediction_tools import predict_conversion
from tools.priority_tools import calculate_priority, rank_top_leads


def _config() -> dict:
    return {"configurable": {"thread_id": uuid.uuid4().hex, "force_mock": True}}


def _run(task: str, graph=None, config=None):
    app = graph or compile_sales_agent(checkpointer=MemorySaver(), force_mock=True)
    cfg = config or _config()
    app.invoke(
        {"messages": [HumanMessage(content=task)], "tool_results": [], "execution_trace": []},
        cfg,
    )
    return app, cfg, app.get_state(cfg)


class AgentGraphTests(unittest.TestCase):
    def test_graph_compiles(self) -> None:
        graph = compile_sales_agent(checkpointer=MemorySaver(), force_mock=True)
        self.assertTrue(hasattr(graph, "invoke"))

    def test_tool_schemas_exist(self) -> None:
        names = {tool.name for tool in ALL_TOOLS}
        expected = {
            "get_lead",
            "search_leads",
            "get_customer_history",
            "predict_conversion",
            "calculate_priority",
            "rank_top_leads",
            "explain_lead",
            "recommend_action",
            "generate_outreach",
            "record_agent_recommendation",
        }
        self.assertEqual(names, expected)
        lead = get_lead.invoke({"lead_id": "LD-0027"})
        self.assertEqual(lead["lead_id"], "LD-0027")
        pred = predict_conversion.invoke({"lead_id": "LD-0027"})
        self.assertIn("probability", pred)
        self.assertGreaterEqual(pred["probability"], 0)
        self.assertLessEqual(pred["probability"], 1)
        prio = calculate_priority.invoke({"lead_id": "LD-0027"})
        self.assertIn("priority_score", prio)

    def test_invalid_lead_id(self) -> None:
        missing = get_lead.invoke({"lead_id": "LD-9998"})
        self.assertIn("error", missing)
        app, cfg, snapshot = _run("Analyze lead LD-9998 and tell me what to do next.")
        summary = snapshot.values.get("execution_summary") or ""
        self.assertIn("Unknown lead_id", summary)
        tools_used = [item["tool"] for item in snapshot.values.get("execution_trace") or []]
        self.assertIn("get_lead", tools_used)
        self.assertNotIn("generate_outreach", tools_used)

    def test_single_lead_analysis_uses_multiple_tools(self) -> None:
        app, cfg, snapshot = _run(
            "Analyze lead LD-0027 and tell me what the salesperson should do next."
        )
        tools_used = [item["tool"] for item in snapshot.values.get("execution_trace") or []]
        for name in ("get_lead", "predict_conversion", "calculate_priority", "explain_lead", "recommend_action"):
            self.assertIn(name, tools_used)
        self.assertNotIn("record_agent_recommendation", tools_used)
        self.assertGreaterEqual(len(tools_used), 5)
        self.assertTrue(snapshot.values.get("execution_summary"))

    def test_explain_only_stops_before_outreach(self) -> None:
        app, cfg, snapshot = _run("Why should we contact LD-0013?")
        tools_used = [item["tool"] for item in snapshot.values.get("execution_trace") or []]
        self.assertEqual(
            tools_used,
            ["get_lead", "predict_conversion", "calculate_priority", "explain_lead"],
        )
        self.assertNotIn("generate_outreach", tools_used)
        self.assertNotIn("record_agent_recommendation", tools_used)

    def test_top10_uses_rank_before_genai_and_not_full_crm_explanations(self) -> None:
        app, cfg, snapshot = _run(
            "Your sales team can contact only 10 leads today. Prepare today's sales priorities."
        )
        tools_used = [item["tool"] for item in snapshot.values.get("execution_trace") or []]
        self.assertEqual(tools_used[0], "rank_top_leads")
        self.assertNotIn("explain_lead", tools_used)
        self.assertNotIn("generate_outreach", tools_used)
        self.assertEqual(tools_used.count("recommend_action"), 10)
        ranked = rank_top_leads.invoke({"limit": 10})
        self.assertEqual(ranked["count"], 10)

    def test_outreach_triggers_approval_interrupt(self) -> None:
        app = compile_sales_agent(checkpointer=MemorySaver(), force_mock=True)
        cfg = _config()
        app.invoke(
            {
                "messages": [HumanMessage(content="Prepare lead LD-0013 for salesperson outreach.")],
                "tool_results": [],
                "execution_trace": [],
            },
            cfg,
        )
        interrupts = list(app.get_state(cfg).interrupts or [])
        self.assertTrue(interrupts)
        payload = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
        if isinstance(payload, tuple):
            payload = payload[0] if payload else {}
        if isinstance(payload, dict):
            self.assertEqual(payload.get("type"), "approval")
            self.assertEqual(payload.get("lead"), "LD-0013")
        tools_used = [item["tool"] for item in app.get_state(cfg).values.get("execution_trace") or []]
        self.assertIn("generate_outreach", tools_used)
        self.assertIn("explain_lead", tools_used)

    def test_cancel_does_not_write_insights(self) -> None:
        before = get_lead_insights("LD-0013")
        before_text = None if before is None else before.get("ai_explanation")
        app = compile_sales_agent(checkpointer=MemorySaver(), force_mock=True)
        cfg = _config()
        app.invoke(
            {
                "messages": [HumanMessage(content="Prepare lead LD-0013 for salesperson outreach.")],
                "tool_results": [],
                "execution_trace": [],
            },
            cfg,
        )
        self.assertTrue(app.get_state(cfg).interrupts)
        app.invoke(Command(resume="CANCEL"), cfg)
        after = get_lead_insights("LD-0013")
        after_text = None if after is None else after.get("ai_explanation")
        self.assertEqual(after_text, before_text)
        summary = app.get_state(cfg).values.get("execution_summary") or ""
        self.assertIn("cancelled", summary.lower())

    def test_classify_goals_differ(self) -> None:
        self.assertEqual(classify_goal("Why should we contact LD-0013?"), "explain")
        self.assertEqual(classify_goal("Prepare lead LD-0013 for salesperson outreach."), "outreach")
        self.assertEqual(
            classify_goal("Prepare today's sales priorities for a team that can contact only 10 leads."),
            "prioritize",
        )


if __name__ == "__main__":
    unittest.main()
