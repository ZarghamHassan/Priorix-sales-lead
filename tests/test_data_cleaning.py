"""Tests for lead validation."""

from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path

from src.data_cleaning import (
    LeadValidationError,
    clean_leads,
    validate_leads,
)
from src.data_generator import generate_leads, save_leads_csv
from tests.helpers import sample_lead


class ValidationTests(unittest.TestCase):
    def test_valid_batch_passes(self) -> None:
        leads = generate_leads(n=500, seed=42)
        report = validate_leads(leads, expected_count=500)
        self.assertTrue(report.is_valid)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.record_count, 500)

    def test_expected_count_mismatch(self) -> None:
        report = validate_leads([sample_lead()], expected_count=500)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("expected 500" in error for error in report.errors))

    def test_duplicate_lead_ids(self) -> None:
        first = sample_lead(lead_id="LD-0001", company_name="Alpha Ltd")
        second = sample_lead(lead_id="LD-0001", company_name="Beta Ltd")
        report = validate_leads([first, second], expected_count=2)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("not unique" in error and "lead_id" in error for error in report.errors))

    def test_duplicate_company_names(self) -> None:
        first = sample_lead(lead_id="LD-0001", company_name="Same Co Ltd")
        second = sample_lead(lead_id="LD-0002", company_name="Same Co Ltd")
        report = validate_leads([first, second], expected_count=2)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("company_name" in error for error in report.errors))

    def test_negative_counts(self) -> None:
        lead = sample_lead(website_visits=-3, previous_calls=-1)
        report = validate_leads([lead], expected_count=1)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("website_visits" in error for error in report.errors))
        self.assertTrue(any("previous_calls" in error for error in report.errors))

    def test_emails_opened_cannot_exceed_sent(self) -> None:
        lead = sample_lead(emails_sent=3, emails_opened=9)
        report = validate_leads([lead], expected_count=1)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("emails_opened" in error for error in report.errors))

    def test_converted_must_be_zero_or_one(self) -> None:
        lead = sample_lead()
        lead.converted = 2
        report = validate_leads([lead], expected_count=1)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("converted" in error for error in report.errors))

    def test_negative_revenue_and_days(self) -> None:
        lead = sample_lead(annual_revenue_cr=-1.0, days_since_last_contact=-4)
        report = validate_leads([lead], expected_count=1)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("annual_revenue_cr" in error for error in report.errors))
        self.assertTrue(any("days_since_last_contact" in error for error in report.errors))

    def test_future_date_is_invalid(self) -> None:
        lead = sample_lead(lead_created_date=date(2027, 1, 1))
        report = validate_leads([lead], expected_count=1)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("future" in error for error in report.errors))

    def test_raise_if_invalid(self) -> None:
        report = validate_leads([sample_lead(website_visits=-1)], expected_count=1)
        with self.assertRaises(LeadValidationError):
            report.raise_if_invalid()

    def test_clean_leads_writes_processed_copy_without_changing_values(self) -> None:
        leads = generate_leads(n=500, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.csv"
            processed = Path(tmp) / "processed.csv"
            save_leads_csv(leads, raw)
            result = clean_leads(raw, processed, expected_count=500)
            self.assertEqual(result, processed)
            self.assertTrue(processed.exists())
            self.assertEqual(raw.read_text(encoding="utf-8"), processed.read_text(encoding="utf-8"))

    def test_clean_leads_raises_on_invalid_file(self) -> None:
        bad = sample_lead(emails_sent=1, emails_opened=4)
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.csv"
            save_leads_csv([bad], raw)
            with self.assertRaises(LeadValidationError):
                clean_leads(raw, Path(tmp) / "out.csv", expected_count=1)


if __name__ == "__main__":
    unittest.main()
