"""Mock-mode walkthrough for one CRM lead plus one high-ranked lead."""

from __future__ import annotations

from database.database import count_leads, get_all_leads, get_lead_by_id
from src.llm.brief import build_brief
from src.llm.client import LLMSettings, get_client
from src.llm.service import explain_lead, generate_outreach, recommend_action
from src.priority_engine import rank_leads


def _print_block(title: str, body: str) -> None:
    print(f"\n=== {title} ===")
    print(body)


def walkthrough(lead_id: str, client) -> None:
    lead = get_lead_by_id(lead_id)
    if lead is None:
        raise SystemExit(f"Lead {lead_id} not in CRM. Run `python3 -m src.bootstrap` first.")
    brief = build_brief(lead)
    facts = brief["facts"]
    models = brief["model_outputs"]
    explanation = explain_lead(lead, client=client)
    action = recommend_action(lead, client=client)
    outreach = generate_outreach(
        lead, recommended_action=action.recommended_action, client=client
    )

    _print_block(
        f"{lead_id} CRM facts",
        "\n".join(f"{key}: {value}" for key, value in facts.items()),
    )
    _print_block(
        "Conversion prediction",
        f"probability: {models['conversion_probability']:.3f}\n"
        f"predicted_class: {models['predicted_class']}\n"
        f"model_name: {models['model_name']}",
    )
    _print_block(
        "Priority score",
        f"priority_score: {models['priority_score']}\n"
        f"category: {models['priority_category']}\n"
        f"deal_value_score: {models['deal_value_score']}\n"
        f"engagement_score: {models['engagement_score']}\n"
        f"recency_score: {models['recency_score']}",
    )
    _print_block(
        "AI explanation",
        f"{explanation.summary}\n\nKey factors:\n- "
        + "\n- ".join(explanation.key_factors)
        + "\n\nCaveats:\n- "
        + "\n- ".join(explanation.caveats),
    )
    _print_block(
        "Recommended action",
        f"{action.recommended_action} (urgency={action.urgency}, "
        f"confidence={action.confidence})\n{action.rationale}",
    )
    _print_block(
        "Generated outreach",
        f"Subject: {outreach.subject}\nTone: {outreach.tone}\n\n{outreach.message}",
    )


def main() -> None:
    settings = LLMSettings.from_env()
    print(f"LLM_MODE={settings.mode} provider={settings.provider} model={settings.model}")
    client = get_client(settings)
    before = count_leads()
    walkthrough("LD-0027", client)
    top = rank_leads(get_all_leads(), limit=1)
    walkthrough(top[0].lead_id, client)
    after = count_leads()
    print(f"\nCRM row count before={before} after={after}")
    if before != after:
        raise SystemExit("CRM row count changed; Module 4 must not write leads.")


if __name__ == "__main__":
    main()
