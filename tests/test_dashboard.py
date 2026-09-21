"""Module 6 dashboard tests. No Streamlit server, no network."""

from __future__ import annotations

import unittest
from pathlib import Path

from agent.runtime import build_graph, new_thread_id, resume_agent_task, start_agent_task
from dashboard.data import (
    agent_analyze_handoff,
    filter_leads,
    kpis,
    lead_detail,
    prioritization_lead_snapshot,
    scored_table,
    top_priorities,
)
from database.database import count_leads, get_lead_insights
from src.bootstrap import ensure_crm


class DashboardDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_crm()

    def test_app_py_is_streamlit_entry(self) -> None:
        text = Path("app.py").read_text(encoding="utf-8")
        self.assertIn("dashboard.ui", text)
        self.assertIn("main()", text)

    def test_core_data_loads(self) -> None:
        frame = scored_table()
        self.assertEqual(len(frame), 500)
        self.assertEqual(count_leads(), 500)
        metrics = kpis(frame)
        self.assertEqual(metrics["total_leads"], 500)
        self.assertEqual(metrics["converted_leads"], 129)
        self.assertEqual(metrics["daily_capacity"], 10)
        self.assertIn(metrics["llm_mode"], {"MOCK", "LIVE", "TEST"})

    def test_top_ten_from_priority_engine(self) -> None:
        top = top_priorities(10)
        self.assertEqual(len(top), 10)
        self.assertEqual(top.iloc[0]["lead_id"], "LD-0013")
        scores = top["priority_score"].tolist()
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_selected_lead_analysis(self) -> None:
        detail = lead_detail("LD-0027")
        self.assertEqual(detail["facts"]["company_name"], "Brightwell Cloud Works")
        self.assertIn("probability", detail["prediction"])
        self.assertGreaterEqual(detail["row"]["priority_score"], 0)

    def test_invalid_lead_raises(self) -> None:
        with self.assertRaises(KeyError):
            lead_detail("LD-9999")

    def test_filter_reuses_crm_search(self) -> None:
        from dashboard.data import filter_leads

        rows = filter_leads(industry="SaaS")
        self.assertFalse(rows.empty)
        self.assertTrue((rows["industry"] == "SaaS").all())

    def test_dashboard_packages_import(self) -> None:
        import agent.runtime
        import dashboard.data
        import dashboard.ui

        self.assertTrue(hasattr(agent.runtime, "start_agent_task"))
        self.assertTrue(hasattr(dashboard.data, "kpis"))
        self.assertTrue(hasattr(dashboard.ui, "main"))
        ui = Path("dashboard/ui.py").read_text(encoding="utf-8")
        self.assertNotIn("smtplib", ui)
        self.assertNotIn("send_email", ui)
        self.assertIn("human review required", ui.lower())

    def test_agent_task_widget_uses_separate_session_key(self) -> None:
        ui = Path("dashboard/ui.py").read_text(encoding="utf-8")
        agent_fn = ui.split("def page_agent()")[1].split("def page_demo()")[0]
        self.assertIn('key="agent_task_input"', agent_fn)
        self.assertIn("on_click=_set_agent_task_input", agent_fn)
        self.assertNotIn('st.session_state["agent_task"] =', ui)
        self.assertNotIn("st.session_state['agent_task'] =", ui)
        self.assertIn('st.session_state["agent_task_input"]', agent_fn)


class DashboardAgentTests(unittest.TestCase):
    def test_agent_analyze_mock(self) -> None:
        graph, mock = build_graph(force_mock=True)
        self.assertTrue(mock or True)
        report = start_agent_task(
            graph,
            "Analyze lead LD-0027 and tell me what the salesperson should do next.",
            thread_id=new_thread_id(),
            force_mock=True,
        )
        tools = [item["tool"] for item in report["execution_trace"]]
        self.assertIn("get_lead", tools)
        self.assertIn("recommend_action", tools)
        self.assertIsNone(report["pending_approval"])

    def test_cancel_does_not_write(self) -> None:
        before = get_lead_insights("LD-0013")
        before_text = None if before is None else before.get("generated_message")
        graph, _ = build_graph(force_mock=True)
        thread = new_thread_id()
        report = start_agent_task(
            graph,
            "Prepare lead LD-0013 for salesperson outreach.",
            thread_id=thread,
            force_mock=True,
        )
        self.assertIsNotNone(report["pending_approval"])
        resumed = resume_agent_task(
            graph, thread_id=thread, force_mock=True, decision="CANCEL"
        )
        after = get_lead_insights("LD-0013")
        after_text = None if after is None else after.get("generated_message")
        self.assertEqual(after_text, before_text)
        self.assertIn("cancelled", (resumed.get("execution_summary") or "").lower())
        self.assertEqual(count_leads(), 500)

    def test_approve_records_insights(self) -> None:
        graph, _ = build_graph(force_mock=True)
        thread = new_thread_id()
        start_agent_task(
            graph,
            "Prepare lead LD-0013 for salesperson outreach.",
            thread_id=thread,
            force_mock=True,
        )
        resume_agent_task(graph, thread_id=thread, force_mock=True, decision="APPROVE")
        stored = get_lead_insights("LD-0013")
        self.assertIsNotNone(stored)
        self.assertTrue(stored.get("recommended_action"))
        self.assertTrue(stored.get("generated_message"))
        self.assertEqual(count_leads(), 500)


class AgentPresentationTests(unittest.TestCase):
    def test_analyze_ld0027_has_classroom_fields(self) -> None:
        from dashboard.agent_view import build_agent_decision

        graph, _ = build_graph(force_mock=True)
        report = start_agent_task(
            graph,
            "Analyze lead LD-0027 and tell me what the salesperson should do next.",
            thread_id=new_thread_id(),
            force_mock=True,
        )
        view = build_agent_decision(report)
        self.assertIsNotNone(view)
        self.assertEqual(view["company_name"], "Brightwell Cloud Works")
        self.assertIsInstance(view["conversion_probability"], float)
        self.assertIsInstance(view["priority_score"], float)
        self.assertIn(view["priority_category"], {"HIGH", "MEDIUM", "LOW"})
        self.assertTrue(view["signals"])
        self.assertTrue(view["recommended_action"])
        self.assertTrue(view["rationale"])
        self.assertIn(view["urgency"], {"high", "medium", "low"})
        self.assertIsNone(view["outreach"])
        ui = Path("dashboard/ui.py").read_text(encoding="utf-8")
        self.assertIn("Technical Details", ui)
        trace_fn = ui.split("def render_trace")[1].split("def _urgency_label")[0]
        self.assertNotIn("Agent summary", trace_fn)

    def test_outreach_ld0013_includes_draft_and_approval(self) -> None:
        from dashboard.agent_view import build_agent_decision

        graph, _ = build_graph(force_mock=True)
        report = start_agent_task(
            graph,
            "Prepare lead LD-0013 for salesperson outreach.",
            thread_id=new_thread_id(),
            force_mock=True,
        )
        view = build_agent_decision(report)
        self.assertIsNotNone(report["pending_approval"])
        self.assertTrue(view["outreach"])
        self.assertTrue(view["outreach"].get("message"))
        self.assertEqual(view["company_name"], "Ridge Security Industries")

    def test_meridian_if_present(self) -> None:
        from dashboard.agent_view import build_agent_decision
        from database.database import get_lead_by_company_name

        found = get_lead_by_company_name("Meridian Apex Systems")
        if found is None:
            self.skipTest("Meridian Apex Systems is not in the CRM")
        graph, _ = build_graph(force_mock=True)
        report = start_agent_task(
            graph,
            f"Analyze lead {found.lead_id} and tell me what the salesperson should do next.",
            thread_id=new_thread_id(),
            force_mock=True,
        )
        view = build_agent_decision(report)
        self.assertEqual(view["company_name"], "Meridian Apex Systems")
        self.assertGreaterEqual(view["priority_score"], 0)


class LeadPrioritizationPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_crm()

    def test_selected_lead_uses_existing_scores_and_recommendation(self) -> None:
        from database.database import get_lead_by_id
        from src.config import ALLOWED_ACTIONS
        from src.llm.service import recommend_action
        from models.predictor import predict_conversion

        lead_id = "LD-0013"
        snap = prioritization_lead_snapshot(lead_id)
        table_row = scored_table().loc[scored_table()["lead_id"] == lead_id].iloc[0]
        detail = lead_detail(lead_id)
        pred = predict_conversion(get_lead_by_id(lead_id))
        rec = recommend_action(get_lead_by_id(lead_id))
        self.assertEqual(snap["lead_id"], lead_id)
        self.assertEqual(snap["company_name"], table_row["company_name"])
        self.assertEqual(snap["industry"], table_row["industry"])
        self.assertEqual(snap["location"], table_row["location"])
        self.assertEqual(snap["budget_level"], table_row["budget_level"])
        self.assertEqual(snap["priority_score"], float(table_row["priority_score"]))
        self.assertEqual(snap["priority_category"], table_row["priority_category"])
        self.assertEqual(snap["conversion_probability"], float(pred["probability"]))
        self.assertEqual(snap["conversion_probability"], float(detail["prediction"]["probability"]))
        self.assertEqual(snap["engagement_score"], float(table_row["engagement_score"]))
        self.assertEqual(snap["recency_score"], float(table_row["recency_score"]))
        self.assertEqual(snap["recommended_action"], rec.recommended_action)
        self.assertIn(snap["recommended_action"], ALLOWED_ACTIONS)

    def test_analyze_with_agent_handoff_reuses_existing_agent_task(self) -> None:
        payload = agent_analyze_handoff("LD-0027")
        self.assertEqual(payload["nav"], "AI Sales Agent")
        self.assertEqual(payload["selected_lead_id"], "LD-0027")
        self.assertEqual(
            payload["agent_task_input"],
            "Analyze lead LD-0027 and tell me what the salesperson should do next.",
        )
        ui = Path("dashboard/ui.py").read_text(encoding="utf-8")
        page = ui.split("def page_prioritization()")[1].split("def page_analysis()")[0]
        self.assertIn("Analyze with Agent", page)
        self.assertIn("on_click=_handoff_prio_to_agent", page)
        self.assertIn("prio_lead_table", page)
        self.assertNotIn("start_agent_task", page)
        self.assertNotIn("Open in Lead Analysis", page)
        self.assertIn("Lead Details", page)
        self.assertIn("AI Prioritization", page)
        self.assertIn("Recommended Action", page)
        self.assertIn("inspect-metrics", page)
        self.assertNotIn("st.write(", page)

    def test_handoff_rejects_unknown_lead(self) -> None:
        with self.assertRaises(KeyError):
            agent_analyze_handoff("LD-9999")
        with self.assertRaises(KeyError):
            prioritization_lead_snapshot("LD-9999")

    def test_prioritization_table_order_unchanged(self) -> None:
        rows = filter_leads()
        scores = rows["priority_score"].tolist()
        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main()
