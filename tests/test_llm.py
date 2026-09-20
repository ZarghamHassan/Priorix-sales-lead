"""Module 4 GenAI tests. All cases use mock/scripted clients — no network."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from database.database import count_leads, get_all_leads, get_lead_by_id
from src.config import ALLOWED_ACTIONS
from src.llm.brief import CRM_FACT_FIELDS, build_brief
from src.llm.client import LLMConfigError, LLMResponseError, LLMSettings, OpenAIClient, get_client
from src.llm.mock import MockLLM
from src.llm.schemas import ActionRecommendation, LLMSchemaError, LeadExplanation, OutreachMessage
from src.llm.service import (
    advise_lead,
    assert_brief_has_only_known_facts,
    explain_lead,
    generate_outreach,
    recommend_action,
)
from tests.helpers import sample_lead


class SchemaTests(unittest.TestCase):
    def test_valid_explanation(self) -> None:
        parsed = LeadExplanation.from_mapping(
            {
                "summary": "Ranked MEDIUM because conversion is high.",
                "key_factors": ["high conversion probability"],
                "caveats": ["synthetic data"],
            }
        )
        self.assertEqual(parsed.key_factors[0], "high conversion probability")

    def test_invalid_action_rejected(self) -> None:
        with self.assertRaises(LLMSchemaError):
            ActionRecommendation.from_mapping(
                {
                    "recommended_action": "Offer a discount",
                    "urgency": "high",
                    "rationale": "Because I said so",
                    "confidence": "high",
                }
            )

    def test_malformed_explanation_rejected(self) -> None:
        with self.assertRaises(LLMSchemaError):
            LeadExplanation.from_mapping({"summary": "only summary"})


class ClientConfigTests(unittest.TestCase):
    def test_mock_mode_from_env(self) -> None:
        with patch.dict(os.environ, {"LLM_MODE": "mock"}, clear=False):
            client = get_client(LLMSettings.from_env())
        self.assertIsInstance(client, MockLLM)

    def test_live_mode_without_key_fails_clearly(self) -> None:
        env = {"LLM_MODE": "live", "LLM_PROVIDER": "openai"}
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("OPENAI_API_KEY", None)
            os.environ.pop("LLM_API_KEY", None)
            settings = LLMSettings(
                mode="live",
                provider="openai",
                api_key=None,
                model="gpt-4o-mini",
                temperature=0.2,
                max_retries=1,
            )
            with self.assertRaises(LLMConfigError):
                OpenAIClient(settings)


class ScriptedFailureTests(unittest.TestCase):
    def test_malformed_json_is_not_accepted(self) -> None:
        from src.llm.client import ScriptedClient

        client = ScriptedClient(["this is not json", "still not json"])
        with self.assertRaises(LLMResponseError):
            explain_lead(sample_lead(), client=client)

    def test_invalid_action_from_model_is_rejected(self) -> None:
        from src.llm.client import ScriptedClient

        client = ScriptedClient(
            [
                {
                    "recommended_action": "Ship a free espresso machine",
                    "urgency": "high",
                    "rationale": "Hallucination",
                    "confidence": "high",
                }
            ]
            * 3
        )
        with self.assertRaises(LLMResponseError):
            recommend_action(sample_lead(), client=client)


class MockToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = MockLLM()
        cls.lead = get_lead_by_id("LD-0027") or sample_lead()

    def test_explain_lead_structured(self) -> None:
        result = explain_lead(self.lead, client=self.client)
        self.assertTrue(result.summary)
        self.assertTrue(result.key_factors)
        self.assertTrue(result.caveats)
        self.assertIn("synthetic", " ".join(result.caveats).lower())

    def test_recommend_action_is_allowed(self) -> None:
        result = recommend_action(self.lead, client=self.client)
        self.assertIn(result.recommended_action, ALLOWED_ACTIONS)
        self.assertIn(result.urgency, {"high", "medium", "low"})

    def test_generate_outreach_structured(self) -> None:
        result = generate_outreach(self.lead, client=self.client)
        self.assertTrue(result.subject)
        self.assertTrue(result.message)
        self.assertEqual(result.tone, "professional")
        self.assertIn(self.lead.company_name, result.subject + result.message)

    def test_brief_does_not_add_invented_fact_keys(self) -> None:
        brief = build_brief(self.lead)
        assert_brief_has_only_known_facts(brief)
        self.assertEqual(set(brief["facts"]), set(CRM_FACT_FIELDS))
        self.assertNotIn("pain_points", brief["facts"])
        self.assertNotIn("competitor", brief["facts"])
        self.assertNotIn("decision_maker_name", brief["facts"])

    def test_application_does_not_write_leads(self) -> None:
        before = count_leads()
        advise_lead(self.lead, client=self.client)
        self.assertEqual(count_leads(), before)

    def test_functions_are_independently_callable(self) -> None:
        explain_lead(self.lead, client=self.client)
        recommend_action(self.lead, client=self.client)
        generate_outreach(self.lead, client=self.client)


class HighRankedLeadTests(unittest.TestCase):
    def test_top_lead_mock_pipeline(self) -> None:
        from src.priority_engine import rank_leads

        ranked = rank_leads(get_all_leads(), limit=1)
        lead = get_lead_by_id(ranked[0].lead_id)
        client = MockLLM()
        explanation = explain_lead(lead, client=client)
        action = recommend_action(lead, client=client)
        self.assertIn(str(ranked[0].priority_score), explanation.summary)
        self.assertIn(action.recommended_action, ALLOWED_ACTIONS)


if __name__ == "__main__":
    unittest.main()
