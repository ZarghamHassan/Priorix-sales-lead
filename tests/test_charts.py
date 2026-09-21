"""Command Center chart data tests. Uses live CRM then restores seed 42."""

from __future__ import annotations

import unittest
from datetime import date

from dashboard.charts import conversion_histogram, priority_distribution, scatter_points
from dashboard.data import clear_data_cache, kpis, scored_table
from database.database import count_leads, get_lead_by_company_name
from src.bootstrap import initialize_crm
from src.config import REFERENCE_DATE
from src.crm_ops import add_lead, confirm_delete


MERIDIAN = {
    "company_name": "Meridian Apex Systems",
    "industry": "FinTech",
    "location": "Bengaluru, India",
    "company_size": 4200,
    "annual_revenue_cr": 1450.0,
    "website_visits": 34,
    "emails_sent": 11,
    "emails_opened": 10,
    "previous_calls": 6,
    "demo_requested": True,
    "budget_level": "enterprise",
    "decision_maker_identified": True,
    "days_since_last_contact": 1,
    "previous_conversion": True,
    "lead_created_date": date(2026, 6, 15),
}


class CommandCenterChartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        existing = get_lead_by_company_name("Meridian Apex Systems")
        if existing is not None:
            confirm_delete(existing.lead_id, True)
        if count_leads() != 500:
            initialize_crm()
        clear_data_cache()

    @classmethod
    def tearDownClass(cls) -> None:
        existing = get_lead_by_company_name("Meridian Apex Systems")
        if existing is not None:
            confirm_delete(existing.lead_id, True)
        if count_leads() != 500:
            initialize_crm()
        clear_data_cache()

    def test_original_500_chart_counts(self) -> None:
        frame = scored_table()
        self.assertEqual(len(frame), 500)
        dist = priority_distribution(frame)
        self.assertEqual(list(dist["priority_category"]), ["HIGH", "MEDIUM", "LOW"])
        self.assertEqual(int(dist["leads"].sum()), 500)
        metrics = kpis(frame)
        self.assertEqual(int(dist.loc[dist["priority_category"] == "HIGH", "leads"].iloc[0]), metrics["high_priority"])
        hist = conversion_histogram(frame)
        self.assertEqual(list(hist["bucket"]), ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"])
        self.assertEqual(int(hist["leads"].sum()), 500)
        scatter = scatter_points(frame)
        self.assertEqual(len(scatter), 500)
        self.assertIn("lead_id", scatter.columns)
        self.assertIn("company_name", scatter.columns)

    def test_charts_update_when_meridian_added(self) -> None:
        before = scored_table()
        before_high = int((before["priority_category"] == "HIGH").sum())
        before_n = len(before)
        created = add_lead(MERIDIAN)
        clear_data_cache()
        try:
            after = scored_table()
            self.assertEqual(len(after), before_n + 1)
            self.assertTrue((after["company_name"] == "Meridian Apex Systems").any())
            dist = priority_distribution(after)
            high = int(dist.loc[dist["priority_category"] == "HIGH", "leads"].iloc[0])
            self.assertGreaterEqual(high, before_high)
            row = after.loc[after["company_name"] == "Meridian Apex Systems"].iloc[0]
            self.assertGreaterEqual(float(row["priority_score"]), 80)
            self.assertEqual(row["priority_category"], "HIGH")
            scatter = scatter_points(after)
            self.assertTrue((scatter["company_name"] == "Meridian Apex Systems").any())
            self.assertEqual(int(conversion_histogram(after)["leads"].sum()), before_n + 1)
        finally:
            confirm_delete(created.lead_id, True)
            clear_data_cache()
            self.assertEqual(count_leads(), 500)
            self.assertEqual(len(scored_table()), 500)
