"""Module 2 conversion-prediction tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from database.database import get_all_leads, get_lead_by_id
from models.predictor import (
    ModelNotTrainedError,
    clear_artifact_cache,
    get_prediction_factors,
    predict_conversion,
    predict_conversions,
)
from models.preprocessing import EXCLUDED_FIELDS, leads_to_frame
from models.train_model import load_training_leads, train_and_save
from src.config import DEFAULT_LEAD_COUNT
from tests.helpers import sample_lead


class ConversionModelTests(unittest.TestCase):
    artifacts_dir: Path
    tmp: tempfile.TemporaryDirectory
    leads: list

    @classmethod
    def setUpClass(cls) -> None:
        cls.leads = load_training_leads()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.artifacts_dir = Path(cls.tmp.name) / "artifacts"
        clear_artifact_cache()
        cls.train_result = train_and_save(leads=cls.leads, artifacts_dir=cls.artifacts_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        clear_artifact_cache()
        cls.tmp.cleanup()

    def test_training_loads_the_crm_snapshot(self) -> None:
        self.assertEqual(len(self.leads), DEFAULT_LEAD_COUNT)
        crm = get_all_leads()
        if crm:
            self.assertEqual(len(crm), DEFAULT_LEAD_COUNT)

    def test_artifacts_are_created(self) -> None:
        self.assertTrue((self.artifacts_dir / "model.joblib").exists())
        self.assertTrue((self.artifacts_dir / "preprocessor.joblib").exists())
        metadata_path = self.artifacts_dir / "metadata.json"
        self.assertTrue(metadata_path.exists())
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertIn(metadata["model_name"], {"LogisticRegression", "RandomForest"})
        self.assertEqual(metadata["training_seed"], 42)
        self.assertTrue(metadata["feature_names_raw"])
        self.assertNotIn("lead_id", metadata["feature_names_raw"])
        self.assertNotIn("company_name", metadata["feature_names_raw"])
        self.assertNotIn("converted", metadata["feature_names_raw"])
        self.assertEqual(metadata["train_size"] + metadata["test_size"], DEFAULT_LEAD_COUNT)
        self.assertIn("roc_auc", metadata["selected_holdout_metrics"])
        self.assertIn("cv_metrics", metadata)

    def test_feature_frame_excludes_identifiers_and_label(self) -> None:
        frame = leads_to_frame(self.leads[:3])
        for name in EXCLUDED_FIELDS:
            self.assertNotIn(name, frame.columns)

    def test_individual_prediction_bounds(self) -> None:
        lead = self.leads[0]
        result = predict_conversion(lead, artifacts_dir=self.artifacts_dir)
        self.assertEqual(result["lead_id"], lead.lead_id)
        self.assertGreaterEqual(result["probability"], 0.0)
        self.assertLessEqual(result["probability"], 1.0)
        self.assertIn(result["predicted_class"], (0, 1))
        self.assertEqual(result["model_name"], self.train_result["selected_model_name"])

    def test_batch_prediction(self) -> None:
        results = predict_conversions(self.leads[:10], artifacts_dir=self.artifacts_dir)
        self.assertEqual(len(results), 10)
        self.assertEqual([row["lead_id"] for row in results], [lead.lead_id for lead in self.leads[:10]])
        for row in results:
            self.assertGreaterEqual(row["probability"], 0.0)
            self.assertLessEqual(row["probability"], 1.0)
            self.assertIn(row["predicted_class"], (0, 1))

    def test_unseen_category_does_not_crash(self) -> None:
        lead = sample_lead(
            lead_id="LD-UNSEEN",
            industry="Underwater Mining",
            location="Mars Colony",
            budget_level="enterprise",
        )
        result = predict_conversion(lead, artifacts_dir=self.artifacts_dir)
        self.assertGreaterEqual(result["probability"], 0.0)
        self.assertLessEqual(result["probability"], 1.0)
        self.assertIn(result["predicted_class"], (0, 1))

    def test_mapping_without_converted_can_be_scored(self) -> None:
        lead = self.leads[1]
        payload = lead.to_csv_row()
        payload.pop("converted")
        result = predict_conversion(payload, artifacts_dir=self.artifacts_dir)
        self.assertEqual(result["lead_id"], lead.lead_id)

    def test_prediction_factors_are_structured(self) -> None:
        factors = get_prediction_factors(self.leads[0], artifacts_dir=self.artifacts_dir)
        self.assertIn("factors", factors)
        self.assertTrue(factors["factors"])
        self.assertIn("feature", factors["factors"][0])
        self.assertIn("contribution", factors["factors"][0])

    def test_missing_artifacts_raise_clear_error(self) -> None:
        clear_artifact_cache()
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(ModelNotTrainedError):
                predict_conversion(self.leads[0], artifacts_dir=Path(empty))
        clear_artifact_cache()

    def test_crm_lead_can_be_scored(self) -> None:
        lead = get_lead_by_id("LD-0027")
        if lead is None:
            self.skipTest("SQLite CRM is not initialized")
        result = predict_conversion(lead, artifacts_dir=self.artifacts_dir)
        self.assertEqual(result["lead_id"], "LD-0027")
        self.assertGreaterEqual(result["probability"], 0.0)
        self.assertLessEqual(result["probability"], 1.0)


if __name__ == "__main__":
    unittest.main()
