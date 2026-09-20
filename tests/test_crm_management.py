"""CRM Management tests. Uses the live SQLite CRM then restores seed 42."""

from __future__ import annotations

import unittest
from pathlib import Path

from agent.runtime import build_graph, new_thread_id, resume_agent_task, start_agent_task
from dashboard.data import clear_data_cache, scored_table
from database.database import count_leads, get_lead_by_id, get_lead_insights, next_lead_id
from src.bootstrap import initialize_crm
from src.config import REFERENCE_DATE
from src.crm_ops import add_lead, confirm_delete, edit_lead, reset_demo_data, score_lead
from src.data_cleaning import LeadValidationError
from tools.crm_tools import get_lead


def _sample_fields(**overrides):
    payload = {
        "company_name": "Horizon Pilot CRM Lab",
        "industry": "SaaS",
        "location": "Bengaluru, India",
        "company_size": 80,
        "annual_revenue_cr": 40.0,
        "website_visits": 12,
        "emails_sent": 8,
        "emails_opened": 5,
        "previous_calls": 2,
        "demo_requested": True,
        "budget_level": "high",
        "decision_maker_identified": True,
        "days_since_last_contact": 0,
        "previous_conversion": False,
        "lead_created_date": REFERENCE_DATE,
    }
    payload.update(overrides)
    return payload


class CrmManagementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        initialize_crm()
        clear_data_cache()

    @classmethod
    def tearDownClass(cls) -> None:
        initialize_crm()
        clear_data_cache()

    def setUp(self) -> None:
        if count_leads() != 500:
            initialize_crm()
            clear_data_cache()

    def test_add_lead_generates_unique_id(self) -> None:
        first_id = next_lead_id()
        created = add_lead(_sample_fields(company_name="Northwind Pilot Works"))
        self.assertEqual(created.lead_id, first_id)
        self.assertEqual(count_leads(), 501)
        self.assertIsNotNone(get_lead_by_id(created.lead_id))
        second = add_lead(_sample_fields(company_name="Southwind Pilot Works"))
        self.assertNotEqual(second.lead_id, created.lead_id)
        self.assertEqual(count_leads(), 502)
        confirm_delete(created.lead_id, True)
        confirm_delete(second.lead_id, True)
        self.assertEqual(count_leads(), 500)

    def test_duplicate_company_rejected(self) -> None:
        existing = get_lead_by_id("LD-0027")
        self.assertIsNotNone(existing)
        with self.assertRaises(LeadValidationError):
            add_lead(_sample_fields(company_name=existing.company_name))
        self.assertEqual(count_leads(), 500)

    def test_invalid_numeric_rejected(self) -> None:
        with self.assertRaises((LeadValidationError, ValueError)):
            add_lead(_sample_fields(company_name="Negative Size Labs", company_size=-4))
        with self.assertRaises((LeadValidationError, ValueError)):
            add_lead(_sample_fields(company_name="Negative Revenue Labs", annual_revenue_cr=-1))
        self.assertEqual(count_leads(), 500)

    def test_emails_opened_cannot_exceed_sent(self) -> None:
        with self.assertRaises(LeadValidationError):
            add_lead(
                _sample_fields(
                    company_name="Overopen Mail Labs",
                    emails_sent=2,
                    emails_opened=9,
                )
            )
        self.assertEqual(count_leads(), 500)

    def test_edit_lead_clears_stale_insights(self) -> None:
        created = add_lead(_sample_fields(company_name="Edit Score Labs"))
        scored = score_lead(created.lead_id)
        self.assertIsNotNone(get_lead_insights(created.lead_id))
        before_p = scored["conversion_probability"]
        updated = edit_lead(created.lead_id, {"demo_requested": False, "website_visits": 0})
        self.assertFalse(updated.demo_requested)
        self.assertIsNone(get_lead_insights(created.lead_id))
        after = score_lead(created.lead_id)
        self.assertIsNotNone(get_lead_insights(created.lead_id))
        self.assertNotEqual(before_p, after["conversion_probability"])
        confirm_delete(created.lead_id, True)

    def test_delete_and_cancel(self) -> None:
        created = add_lead(_sample_fields(company_name="Delete Cancel Labs"))
        self.assertFalse(confirm_delete(created.lead_id, False))
        self.assertIsNotNone(get_lead_by_id(created.lead_id))
        self.assertTrue(confirm_delete(created.lead_id, True))
        self.assertIsNone(get_lead_by_id(created.lead_id))
        self.assertIsNone(get_lead_insights(created.lead_id))
        self.assertEqual(count_leads(), 500)

    def test_new_and_edited_leads_can_be_predicted(self) -> None:
        created = add_lead(_sample_fields(company_name="Predictable Pilot Labs"))
        first = score_lead(created.lead_id)
        self.assertGreaterEqual(first["conversion_probability"], 0.0)
        self.assertLessEqual(first["conversion_probability"], 1.0)
        self.assertIn(first["priority_category"], {"HIGH", "MEDIUM", "LOW"})
        edit_lead(created.lead_id, {"demo_requested": False})
        second = score_lead(created.lead_id)
        self.assertIn("conversion_probability", second)
        confirm_delete(created.lead_id, True)

    def test_deleted_lead_cannot_be_retrieved(self) -> None:
        created = add_lead(_sample_fields(company_name="Gone Pilot Labs"))
        lead_id = created.lead_id
        confirm_delete(lead_id, True)
        self.assertIsNone(get_lead_by_id(lead_id))
        missing = get_lead.invoke({"lead_id": lead_id})
        self.assertIn("error", missing)

    def test_agent_sees_added_and_edited_leads(self) -> None:
        created = add_lead(_sample_fields(company_name="Agent Visible Labs"))
        graph, _ = build_graph(force_mock=True)
        report = start_agent_task(
            graph,
            f"Analyze lead {created.lead_id} and tell me what the salesperson should do next.",
            thread_id=new_thread_id(),
            force_mock=True,
        )
        tools = [item["tool"] for item in report["execution_trace"]]
        self.assertIn("get_lead", tools)
        facts = get_lead.invoke({"lead_id": created.lead_id})
        self.assertEqual(facts["company_name"], "Agent Visible Labs")
        self.assertTrue(facts["demo_requested"])

        edit_lead(created.lead_id, {"demo_requested": False, "website_visits": 1})
        facts2 = get_lead.invoke({"lead_id": created.lead_id})
        self.assertFalse(facts2["demo_requested"])
        self.assertEqual(facts2["website_visits"], 1)
        report2 = start_agent_task(
            graph,
            f"Analyze lead {created.lead_id} and tell me what the salesperson should do next.",
            thread_id=new_thread_id(),
            force_mock=True,
        )
        self.assertIn("get_lead", [item["tool"] for item in report2["execution_trace"]])
        confirm_delete(created.lead_id, True)
        missing = start_agent_task(
            graph,
            f"Analyze lead {created.lead_id} and tell me what the salesperson should do next.",
            thread_id=new_thread_id(),
            force_mock=True,
        )
        get_results = [item for item in missing["tool_results"] if item.get("tool") == "get_lead"]
        self.assertTrue(get_results)
        self.assertIn("error", get_results[0]["result"])

    def test_reset_restores_exactly_500(self) -> None:
        add_lead(_sample_fields(company_name="Temporary Reset Labs"))
        self.assertEqual(count_leads(), 501)
        total = reset_demo_data()
        clear_data_cache()
        self.assertEqual(total, 500)
        self.assertEqual(count_leads(), 500)
        self.assertIsNotNone(get_lead_by_id("LD-0027"))
        self.assertEqual(len(scored_table()), 500)

    def test_approval_flow_still_works_after_crm_ops(self) -> None:
        graph, _ = build_graph(force_mock=True)
        thread = new_thread_id()
        start_agent_task(
            graph,
            "Prepare lead LD-0013 for salesperson outreach.",
            thread_id=thread,
            force_mock=True,
        )
        before = get_lead_insights("LD-0013")
        before_text = None if before is None else before.get("generated_message")
        thread_c = new_thread_id()
        start_agent_task(
            graph,
            "Prepare lead LD-0013 for salesperson outreach.",
            thread_id=thread_c,
            force_mock=True,
        )
        resume_agent_task(graph, thread_id=thread_c, force_mock=True, decision="CANCEL")
        after_cancel = get_lead_insights("LD-0013")
        after_text = None if after_cancel is None else after_cancel.get("generated_message")
        self.assertEqual(after_text, before_text)
        resume_agent_task(graph, thread_id=thread, force_mock=True, decision="APPROVE")
        stored = get_lead_insights("LD-0013")
        self.assertTrue(stored.get("recommended_action"))
        self.assertEqual(count_leads(), 500)

    def test_streamlit_agent_task_fix_remains(self) -> None:
        ui = Path("dashboard/ui.py").read_text(encoding="utf-8")
        crm = Path("dashboard/crm_page.py").read_text(encoding="utf-8")
        self.assertIn('key="agent_task_input"', ui)
        self.assertNotIn('st.session_state["agent_task"] =', ui)
        self.assertNotIn('st.session_state["agent_task"] =', crm)
        self.assertIn("on_click=_set_agent_task_input", ui)
        self.assertIn("CRM Management", ui)


class CrmModeUiTests(unittest.TestCase):
    def test_default_crm_mode_is_browse(self) -> None:
        from dashboard.crm_page import ensure_crm_mode

        session: dict = {}
        self.assertEqual(ensure_crm_mode(session), "browse")
        self.assertEqual(session["crm_mode"], "browse")

    def test_add_lead_switches_to_add_mode(self) -> None:
        from dashboard.crm_page import apply_crm_mode, crm_ui_sections

        session = {"crm_mode": "browse"}
        apply_crm_mode(session, "add")
        self.assertEqual(session["crm_mode"], "add")
        sections = crm_ui_sections("add")
        self.assertIn("add_form", sections)
        self.assertNotIn("filters", sections)
        self.assertNotIn("table", sections)

    def test_cancel_and_successful_add_return_to_browse(self) -> None:
        from dashboard.crm_page import apply_crm_mode

        session = {"crm_mode": "add", "crm_form_nonce": 0}
        apply_crm_mode(session, "browse", discard_form=True)
        self.assertEqual(session["crm_mode"], "browse")
        self.assertEqual(session["crm_form_nonce"], 1)
        session["crm_mode"] = "add"
        apply_crm_mode(session, "browse", discard_form=True)
        self.assertEqual(session["crm_mode"], "browse")

    def test_other_modes_hide_browse_components(self) -> None:
        from dashboard.crm_page import crm_ui_sections

        for mode in ("add", "edit", "delete", "reset"):
            sections = crm_ui_sections(mode)
            self.assertNotIn("filters", sections, mode)
            self.assertNotIn("table", sections, mode)
            self.assertNotIn("actions", sections, mode)
            self.assertIn("back", sections)

    def test_page_renders_one_mode_branch(self) -> None:
        source = Path("dashboard/crm_page.py").read_text(encoding="utf-8")
        browse = source.split("def render_browse()")[1].split("def render_add()")[0]
        add = source.split("def render_add()")[1].split("def render_edit()")[0]
        edit = source.split("def render_edit()")[1].split("def render_delete()")[0]
        delete = source.split("def render_delete()")[1].split("def render_reset()")[0]
        reset = source.split("def render_reset()")[1].split("def page_crm()")[0]
        dispatcher = source.split("def page_crm()")[1]
        self.assertIn("Search / filters", browse)
        self.assertIn("st.dataframe", browse)
        for body in (add, edit, delete, reset):
            self.assertNotIn("Search / filters", body)
            self.assertNotIn("st.dataframe", body)
            self.assertIn("_back_row()", body)
        self.assertIn("Back to CRM", source)
        self.assertIn('if mode == "browse":', dispatcher)
        self.assertIn("render_browse()", dispatcher)
        self.assertIn("render_add()", dispatcher)
        self.assertIn("render_edit()", dispatcher)
        self.assertIn("render_delete()", dispatcher)
        self.assertIn("render_reset()", dispatcher)
        self.assertNotIn('key="crm_mode"', source)
        self.assertNotIn('st.session_state["agent_task"] =', source)
