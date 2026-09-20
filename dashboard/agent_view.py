"""Presentation helpers for the AI Sales Agent page. No scoring or agent logic."""

from __future__ import annotations

from typing import Any


def last_tool_result(results: list[dict[str, Any]], tool_name: str) -> dict[str, Any] | None:
    matches = [item.get("result") for item in results if item.get("tool") == tool_name]
    payload = matches[-1] if matches else None
    return payload if isinstance(payload, dict) else None


def build_agent_decision(report: dict[str, Any] | None) -> dict[str, Any] | None:
    """Shape existing tool_results into a classroom-friendly decision view."""
    if not report:
        return None
    results = list(report.get("tool_results") or [])
    if not results and not report.get("execution_trace"):
        return None
    lead = last_tool_result(results, "get_lead") or {}
    prediction = last_tool_result(results, "predict_conversion") or {}
    priority = last_tool_result(results, "calculate_priority") or {}
    explanation = last_tool_result(results, "explain_lead") or {}
    recommendation = last_tool_result(results, "recommend_action") or {}
    outreach = last_tool_result(results, "generate_outreach") or {}
    ranked = last_tool_result(results, "rank_top_leads") or {}
    lead_id = report.get("current_lead_id") or lead.get("lead_id") or prediction.get("lead_id")
    signals = list(priority.get("top_factors") or explanation.get("key_factors") or [])
    missing = bool(lead.get("error") or prediction.get("error") or priority.get("error"))
    return {
        "lead_id": lead_id,
        "company_name": lead.get("company_name"),
        "missing": missing,
        "missing_message": lead.get("error") or prediction.get("error") or priority.get("error"),
        "conversion_probability": prediction.get("probability"),
        "predicted_class": prediction.get("predicted_class"),
        "model_name": prediction.get("model_name"),
        "priority_score": priority.get("priority_score"),
        "priority_category": priority.get("priority_category"),
        "deal_value_score": priority.get("deal_value_score"),
        "engagement_score": priority.get("engagement_score"),
        "recency_score": priority.get("recency_score"),
        "signals": signals,
        "recommended_action": recommendation.get("recommended_action"),
        "urgency": recommendation.get("urgency"),
        "rationale": recommendation.get("rationale"),
        "outreach": outreach if outreach and not outreach.get("error") and outreach.get("message") else None,
        "ranked_leads": ranked.get("leads") if ranked else None,
        "execution_summary": report.get("execution_summary"),
        "thread_id": report.get("thread_id"),
        "final_recommendation": report.get("final_recommendation"),
    }
