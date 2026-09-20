"""Agent-facing tools. Business logic stays in Modules 1–4."""

from tools.action_tools import record_agent_recommendation
from tools.crm_tools import get_customer_history, get_lead, search_leads
from tools.genai_tools import explain_lead, generate_outreach, recommend_action
from tools.prediction_tools import predict_conversion
from tools.priority_tools import calculate_priority, rank_top_leads

ALL_TOOLS = [
    get_lead,
    search_leads,
    get_customer_history,
    predict_conversion,
    calculate_priority,
    rank_top_leads,
    explain_lead,
    recommend_action,
    generate_outreach,
    record_agent_recommendation,
]

TOOL_PURPOSE = {
    "get_lead": "Retrieve CRM data",
    "search_leads": "Search CRM leads",
    "get_customer_history": "Retrieve recorded CRM activity",
    "predict_conversion": "Estimate conversion probability",
    "calculate_priority": "Calculate business priority",
    "rank_top_leads": "Deterministically rank today's queue",
    "explain_lead": "Explain ranking in salesperson language",
    "recommend_action": "Determine next sales action",
    "generate_outreach": "Draft outreach from verified facts",
    "record_agent_recommendation": "Record recommendation after approval",
}

TOOL_BY_NAME = {tool.name: tool for tool in ALL_TOOLS}

__all__ = ["ALL_TOOLS", "TOOL_PURPOSE", "TOOL_BY_NAME"]
