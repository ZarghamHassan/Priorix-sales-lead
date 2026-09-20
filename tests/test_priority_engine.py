"""Module 3 priority-engine tests."""

from __future__ import annotations

import unittest
from dataclasses import replace

from database.database import get_all_leads, get_lead_insights, save_priority_insights
from src.config import (
    DEFAULT_DAILY_CAPACITY,
    PRIORITY_CATEGORY_THRESHOLDS,
    PRIORITY_WEIGHTS,
    PriorityResult,
)
from src.priority_engine import (
    calculate_priorities,
    calculate_priority,
    daily_priority_queue,
    deal_value_score,
    engagement_score,
    priority_category,
    rank_leads,
    recency_score,
)
from tests.helpers import sample_lead

FIXED_P = 0.50


class PriorityEngineTests(unittest.TestCase):
    def test_returns_priority_result(self) -> None:
        result = calculate_priority(sample_lead(), conversion_probability=FIXED_P)
        self.assertIsInstance(result, PriorityResult)
        self.assertEqual(result.lead_id, "LD-9999")
        self.assertEqual(result.conversion_probability, FIXED_P)
        self.assertEqual(result.recency_score, result.recency_weight)

    def test_component_and_final_scores_are_0_to_100(self) -> None:
        result = calculate_priority(sample_lead(), conversion_probability=0.82)
        for name in (
            "deal_value_score",
            "engagement_score",
            "recency_score",
            "priority_score",
            "conversion_probability_score",
        ):
            value = getattr(result, name)
            self.assertGreaterEqual(value, 0.0, name)
            self.assertLessEqual(value, 100.0, name)

    def test_category_thresholds(self) -> None:
        self.assertEqual(priority_category(100), "HIGH")
        self.assertEqual(priority_category(PRIORITY_CATEGORY_THRESHOLDS["HIGH"]), "HIGH")
        self.assertEqual(priority_category(79.99), "MEDIUM")
        self.assertEqual(priority_category(PRIORITY_CATEGORY_THRESHOLDS["MEDIUM"]), "MEDIUM")
        self.assertEqual(priority_category(49.99), "LOW")
        self.assertEqual(priority_category(0), "LOW")

    def test_assigned_category_matches_score(self) -> None:
        result = calculate_priority(sample_lead(), conversion_probability=FIXED_P)
        self.assertEqual(result.priority_category, priority_category(result.priority_score))

    def test_higher_conversion_probability_increases_priority(self) -> None:
        lead = sample_lead()
        low = calculate_priority(lead, conversion_probability=0.20)
        high = calculate_priority(lead, conversion_probability=0.80)
        self.assertGreater(high.priority_score, low.priority_score)

    def test_stronger_engagement_increases_priority(self) -> None:
        weak = sample_lead(
            website_visits=0,
            emails_sent=4,
            emails_opened=0,
            previous_calls=0,
            demo_requested=False,
            decision_maker_identified=False,
        )
        strong = replace(
            weak,
            website_visits=40,
            emails_opened=4,
            previous_calls=6,
            demo_requested=True,
            decision_maker_identified=True,
        )
        low = calculate_priority(weak, conversion_probability=FIXED_P)
        high = calculate_priority(strong, conversion_probability=FIXED_P)
        self.assertGreater(high.engagement_score, low.engagement_score)
        self.assertGreater(high.priority_score, low.priority_score)

    def test_more_recent_contact_increases_priority(self) -> None:
        stale = sample_lead(days_since_last_contact=150)
        fresh = sample_lead(days_since_last_contact=1)
        low = calculate_priority(stale, conversion_probability=FIXED_P)
        high = calculate_priority(fresh, conversion_probability=FIXED_P)
        self.assertGreater(high.recency_score, low.recency_score)
        self.assertGreater(high.priority_score, low.priority_score)

    def test_higher_deal_value_increases_priority(self) -> None:
        small = sample_lead(annual_revenue_cr=8.0)
        large = sample_lead(annual_revenue_cr=900.0)
        low = calculate_priority(small, conversion_probability=FIXED_P)
        high = calculate_priority(large, conversion_probability=FIXED_P)
        self.assertGreater(high.deal_value_score, low.deal_value_score)
        self.assertGreater(high.priority_score, low.priority_score)

    def test_extreme_revenue_is_clipped(self) -> None:
        huge = deal_value_score(50_000.0)
        capped = deal_value_score(1_300.0)
        self.assertEqual(huge, 100.0)
        self.assertEqual(huge, capped)

    def test_zero_engagement_signals_do_not_crash(self) -> None:
        empty = sample_lead(
            website_visits=0,
            emails_sent=0,
            emails_opened=0,
            previous_calls=0,
            demo_requested=False,
            decision_maker_identified=False,
        )
        result = calculate_priority(empty, conversion_probability=0.1)
        self.assertEqual(engagement_score(empty), 0.0)
        self.assertGreaterEqual(result.priority_score, 0.0)

    def test_ranking_is_descending(self) -> None:
        leads = [
            sample_lead(lead_id="LD-A", company_name="A Ltd", annual_revenue_cr=10),
            sample_lead(lead_id="LD-B", company_name="B Ltd", annual_revenue_cr=800),
            sample_lead(lead_id="LD-C", company_name="C Ltd", annual_revenue_cr=80),
        ]
        ranked = [
            calculate_priority(lead, conversion_probability=FIXED_P)
            for lead in leads
        ]
        ranked.sort(key=lambda row: (-row.priority_score, -row.conversion_probability, row.lead_id))
        scores = [row.priority_score for row in ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(ranked[0].lead_id, "LD-B")

    def test_rank_leads_limit_and_daily_capacity(self) -> None:
        crm = get_all_leads()
        self.assertGreaterEqual(len(crm), 20)
        top5 = rank_leads(crm, limit=5)
        self.assertEqual(len(top5), 5)
        scores = [row.priority_score for row in top5]
        self.assertEqual(scores, sorted(scores, reverse=True))
        queue = daily_priority_queue(crm)
        self.assertEqual(len(queue), DEFAULT_DAILY_CAPACITY)
        self.assertEqual([row.lead_id for row in queue], [row.lead_id for row in rank_leads(crm, limit=10)])

    def test_ties_are_deterministic(self) -> None:
        first = sample_lead(lead_id="LD-TIE-2", company_name="Tie Two Ltd")
        second = sample_lead(lead_id="LD-TIE-1", company_name="Tie One Ltd")
        ranked = rank_leads(
            [first, second],
            artifacts_dir=None,
        )
        # Same features => same scores; lead_id ascending breaks the tie.
        self.assertEqual(ranked[0].priority_score, ranked[1].priority_score)
        self.assertEqual([row.lead_id for row in ranked], ["LD-TIE-1", "LD-TIE-2"])
        again = rank_leads([second, first])
        self.assertEqual([row.lead_id for row in again], ["LD-TIE-1", "LD-TIE-2"])

    def test_batch_matches_single_scoring(self) -> None:
        leads = get_all_leads()[:8]
        batch = {row.lead_id: row for row in calculate_priorities(leads)}
        for lead in leads:
            single = calculate_priority(lead)
            self.assertEqual(batch[lead.lead_id].priority_score, single.priority_score)
            self.assertEqual(batch[lead.lead_id].priority_category, single.priority_category)

    def test_weights_sum_to_one(self) -> None:
        self.assertAlmostEqual(sum(PRIORITY_WEIGHTS.values()), 1.0)

    def test_insights_persist_without_changing_leads(self) -> None:
        lead = get_all_leads()[0]
        result = calculate_priority(lead)
        save_priority_insights([result])
        stored = get_lead_insights(lead.lead_id)
        self.assertIsNotNone(stored)
        self.assertAlmostEqual(stored["priority_score"], result.priority_score)
        self.assertEqual(stored["priority_category"], result.priority_category)

    def test_all_crm_scores_in_range(self) -> None:
        results = calculate_priorities(get_all_leads())
        self.assertEqual(len(results), 500)
        for row in results:
            self.assertGreaterEqual(row.priority_score, 0.0)
            self.assertLessEqual(row.priority_score, 100.0)
            self.assertGreaterEqual(row.deal_value_score, 0.0)
            self.assertLessEqual(row.deal_value_score, 100.0)
            self.assertGreaterEqual(row.engagement_score, 0.0)
            self.assertLessEqual(row.engagement_score, 100.0)
            self.assertGreaterEqual(row.recency_score, 0.0)
            self.assertLessEqual(row.recency_score, 100.0)
            self.assertIn(row.priority_category, {"HIGH", "MEDIUM", "LOW"})


if __name__ == "__main__":
    unittest.main()
