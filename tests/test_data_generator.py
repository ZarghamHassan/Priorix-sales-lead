"""Tests for synthetic lead generation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config import DEFAULT_LEAD_COUNT, DEFAULT_SEED, LEAD_FIELDS
from src.data_generator import generate_leads, load_leads_csv, save_leads_csv


class GenerateLeadsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.leads = generate_leads(n=DEFAULT_LEAD_COUNT, seed=DEFAULT_SEED)

    def test_generates_exactly_500_records(self) -> None:
        self.assertEqual(len(self.leads), 500)

    def test_lead_ids_are_unique(self) -> None:
        ids = [lead.lead_id for lead in self.leads]
        self.assertEqual(len(ids), len(set(ids)))

    def test_company_names_are_unique(self) -> None:
        names = [lead.company_name for lead in self.leads]
        self.assertEqual(len(names), len(set(names)))

    def test_seed_is_reproducible(self) -> None:
        again = generate_leads(n=DEFAULT_LEAD_COUNT, seed=DEFAULT_SEED)
        self.assertEqual(
            [lead.lead_id for lead in again],
            [lead.lead_id for lead in self.leads],
        )
        self.assertEqual(
            [lead.company_name for lead in again],
            [lead.company_name for lead in self.leads],
        )
        self.assertEqual(
            [lead.converted for lead in again],
            [lead.converted for lead in self.leads],
        )

    def test_conversion_is_not_universal_or_empty(self) -> None:
        converted = sum(lead.converted for lead in self.leads)
        rate = converted / len(self.leads)
        self.assertGreater(converted, 20)
        self.assertLess(converted, 250)
        self.assertGreater(rate, 0.08)
        self.assertLess(rate, 0.45)

    def test_strong_signals_are_not_deterministic(self) -> None:
        strong_losses = [
            lead
            for lead in self.leads
            if lead.demo_requested
            and lead.decision_maker_identified
            and lead.converted == 0
        ]
        weak_wins = [
            lead
            for lead in self.leads
            if not lead.demo_requested
            and not lead.decision_maker_identified
            and lead.converted == 1
        ]
        self.assertGreater(len(strong_losses), 0)
        self.assertGreater(len(weak_wins), 0)

    def test_csv_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "leads.csv"
            save_leads_csv(self.leads, path)
            loaded = load_leads_csv(path)
        self.assertEqual(len(loaded), 500)
        self.assertEqual(list(LEAD_FIELDS), list(loaded[0].to_csv_row().keys()))
        self.assertEqual(loaded[0].lead_id, self.leads[0].lead_id)
        self.assertEqual(loaded[0].company_name, self.leads[0].company_name)
        self.assertEqual(loaded[0].converted, self.leads[0].converted)


if __name__ == "__main__":
    unittest.main()
