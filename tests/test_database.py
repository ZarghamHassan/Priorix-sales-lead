"""Tests for the SQLite CRM."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from database.database import (
    count_leads,
    get_all_leads,
    get_lead_by_id,
    initialize_database,
    insert_leads,
    search_leads,
    update_lead,
)
from src.config import DEFAULT_LEAD_COUNT, DEFAULT_SEED
from src.data_generator import generate_leads


class DatabaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.leads = generate_leads(n=DEFAULT_LEAD_COUNT, seed=DEFAULT_SEED)

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "crm.db"
        initialize_database(self.db_path, reset=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_initialize_database_creates_file_and_empty_table(self) -> None:
        self.assertTrue(self.db_path.exists())
        self.assertEqual(count_leads(self.db_path), 0)

    def test_inserts_500_leads(self) -> None:
        inserted = insert_leads(self.leads, db_path=self.db_path)
        self.assertEqual(inserted, 500)
        self.assertEqual(count_leads(self.db_path), 500)
        self.assertEqual(len(get_all_leads(self.db_path)), 500)

    def test_get_lead_by_id(self) -> None:
        insert_leads(self.leads, db_path=self.db_path)
        found = get_lead_by_id("LD-0001", db_path=self.db_path)
        missing = get_lead_by_id("LD-9999", db_path=self.db_path)
        self.assertIsNotNone(found)
        self.assertEqual(found.lead_id, "LD-0001")
        self.assertEqual(found.company_name, self.leads[0].company_name)
        self.assertIsNone(missing)

    def test_search_leads_by_industry_and_conversion(self) -> None:
        insert_leads(self.leads, db_path=self.db_path)
        industry = self.leads[0].industry
        matches = search_leads(industry=industry, db_path=self.db_path)
        self.assertGreater(len(matches), 0)
        self.assertTrue(all(lead.industry == industry for lead in matches))

        converted = search_leads(converted=1, db_path=self.db_path)
        self.assertTrue(all(lead.converted == 1 for lead in converted))
        self.assertEqual(len(converted), sum(lead.converted for lead in self.leads))

        demos = search_leads(demo_requested=True, industry=industry, db_path=self.db_path)
        self.assertTrue(all(lead.demo_requested and lead.industry == industry for lead in demos))

        name_fragment = self.leads[0].company_name.split()[0]
        named = search_leads(company_name=name_fragment, db_path=self.db_path)
        self.assertTrue(any(lead.lead_id == "LD-0001" for lead in named))

    def test_update_lead(self) -> None:
        insert_leads(self.leads, db_path=self.db_path)
        updated = update_lead(
            "LD-0001",
            {
                "website_visits": 40,
                "days_since_last_contact": 3,
                "demo_requested": True,
            },
            db_path=self.db_path,
        )
        self.assertEqual(updated.website_visits, 40)
        self.assertEqual(updated.days_since_last_contact, 3)
        self.assertTrue(updated.demo_requested)
        reloaded = get_lead_by_id("LD-0001", db_path=self.db_path)
        self.assertEqual(reloaded.website_visits, 40)

    def test_update_lead_rejects_unknown_fields(self) -> None:
        insert_leads(self.leads, db_path=self.db_path)
        with self.assertRaises(ValueError):
            update_lead("LD-0001", {"priority_score": 9}, db_path=self.db_path)

    def test_update_missing_lead(self) -> None:
        insert_leads(self.leads, db_path=self.db_path)
        with self.assertRaises(KeyError):
            update_lead("LD-0000", {"website_visits": 1}, db_path=self.db_path)


if __name__ == "__main__":
    unittest.main()
