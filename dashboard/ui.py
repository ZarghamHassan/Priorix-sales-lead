"""Streamlit AI Sales Command Center. Presentation layer only."""

from __future__ import annotations

import html
import traceback
from typing import Any

import pandas as pd
import streamlit as st

from agent.runtime import build_graph, new_thread_id, resume_agent_task, start_agent_task
from dashboard.agent_view import build_agent_decision
from dashboard.charts import (
    PRIORITY_COLORS,
    PRIORITY_ORDER,
    conversion_bar_chart,
    priority_distribution,
    scatter_chart,
    selected_lead_id_from_event,
)
from dashboard.crm_page import page_crm
from dashboard.data import (
    agent_analyze_handoff,
    clear_data_cache,
    filter_leads,
    kpis,
    lead_detail,
    prioritization_lead_snapshot,
    scored_table,
    top_priorities,
)
from database.database import count_leads, get_lead_by_id
from src.config import ALLOWED_ACTIONS, DEFAULT_DAILY_CAPACITY
from src.llm.client import LLMConfigError, LLMError
from src.bootstrap import ensure_crm
from src.data_cleaning import LeadValidationError
from src.llm.service import explain_lead, generate_outreach, recommend_action

PRESETS = {
    "Analyze LD-0027": "Analyze lead LD-0027 and tell me what the salesperson should do next.",
    "Top 10 Today": "Your sales team can contact only 10 leads today. Prepare today's sales priorities.",
    "Prepare LD-0013": "Prepare lead LD-0013 for salesperson outreach.",
}

NAV = (
    "Command Center",
    "Lead Prioritization",
    "Lead Analysis",
    "AI Sales Agent",
    "CRM Management",
    "Demo / Trace",
)


def _friendly_error(exc: Exception) -> str:
    if isinstance(exc, LeadValidationError):
        return str(exc)
    if isinstance(exc, LLMConfigError):
        return "Live LLM mode needs OPENAI_API_KEY. Switch to LLM_MODE=mock or add a key in .env."
    if isinstance(exc, FileNotFoundError) or "artifacts" in str(exc).lower():
        return "Conversion model artifacts are missing. Train with `python3 -m models.train_model`."
    if isinstance(exc, KeyError):
        return f"That lead was not found: {exc}"
    if isinstance(exc, LLMError):
        return "The language model request failed. Try mock mode, or check the provider."
    return "Something went wrong while loading this view. Enable debug in the sidebar for details."


def _init_state() -> None:
    defaults = {
        "nav": "Command Center",
        "selected_lead_id": "LD-0027",
        "prio_selected_lead_id": None,
        "agent_task_input": PRESETS["Analyze LD-0027"],
        "crm_mode": "browse",
        "agent_thread_id": None,
        "agent_report": None,
        "pending_approval": None,
        "explanation": None,
        "recommendation": None,
        "outreach": None,
        "edit_action": "Follow Up",
        "edit_explanation": "",
        "edit_message": "",
        "debug": False,
        "last_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource
def _graph():
    graph, mock = build_graph()
    return graph, mock


def _badge(category: str) -> str:
    return {"HIGH": "🔴 HIGH", "MEDIUM": "🟠 MEDIUM", "LOW": "⚪ LOW"}.get(str(category), str(category))


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.4rem; max-width: 1280px;}
        h1, h2, h3 {letter-spacing: -0.02em;}
        .kpi-grid {display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; margin-bottom: 1.2rem;}
        .kpi {background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 0.9rem 1rem;}
        .kpi .label {color: #8b949e; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em;}
        .kpi .value {font-size: 1.55rem; font-weight: 650; color: #e6edf3; margin-top: 0.25rem;}
        .status-chip {display: inline-block; background: #21262d; border: 1px solid #30363d;
            border-radius: 999px; padding: 0.2rem 0.7rem; margin-right: 0.35rem; font-size: 0.8rem;}
        .trace-step {border-left: 3px solid #3fb950; padding: 0.45rem 0.8rem; margin: 0.35rem 0;
            background: #161b22; border-radius: 0 8px 8px 0;}
        .trace-wait {border-left-color: #d29922;}
        .draft-note {color: #d29922; font-size: 0.85rem;}
        .decision-wrap {margin: 1rem 0 1.4rem 0;}
        .decision-company {font-size: 1.45rem; font-weight: 650; margin: 0.15rem 0 0.9rem 0;}
        .decision-kpis {display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; margin-bottom: 1rem;}
        .decision-kpi {background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 1rem 1.1rem;}
        .decision-kpi .label {color: #8b949e; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em;}
        .decision-kpi .value {font-size: 2rem; font-weight: 700; margin-top: 0.2rem;}
        .cat-HIGH {color: #f85149;}
        .cat-MEDIUM {color: #d29922;}
        .cat-LOW {color: #8b949e;}
        .action-hero {font-size: 1.55rem; font-weight: 700; margin: 0.2rem 0 0.6rem 0; color: #e6edf3;}
        .section-head {font-size: 0.78rem; letter-spacing: 0.1em; text-transform: uppercase; color: #8b949e; margin: 1.1rem 0 0.4rem 0;}
        .inspect-grid {display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.55rem; margin: 0 0 0.35rem 0;}
        .inspect-field {background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 0.55rem 0.7rem;}
        .inspect-field .label {color: #8b949e; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em;}
        .inspect-field .value {font-size: 0.92rem; font-weight: 600; color: #e6edf3; margin-top: 0.18rem; line-height: 1.25;}
        .inspect-metrics {display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.55rem; margin: 0 0 0.2rem 0;}
        .inspect-metric {background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 0.65rem 0.75rem;}
        .inspect-metric .label {color: #8b949e; font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.08em;}
        .inspect-metric .value {font-size: 1.22rem; font-weight: 700; color: #e6edf3; margin-top: 0.18rem;}
        .inspect-metric .value.cat-HIGH {color: #f85149;}
        .inspect-metric .value.cat-MEDIUM {color: #d29922;}
        .inspect-metric .value.cat-LOW {color: #8b949e;}
        @media (max-width: 900px) {
          .inspect-grid, .inspect-metrics {grid-template-columns: repeat(2, 1fr);}
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _kpi_row(metrics: dict[str, Any]) -> None:
    items = [
        ("Total Leads", f"{metrics['total_leads']}"),
        ("Converted Leads", f"{metrics['converted_leads']}"),
        ("Conversion Rate", f"{metrics['conversion_rate']*100:.1f}%"),
        ("Expected / Predicted Conversions", f"{metrics['predicted_conversions']:.1f}"),
        ("High Priority", f"{metrics['high_priority']}"),
        ("Medium Priority", f"{metrics['medium_priority']}"),
        ("Low Priority", f"{metrics['low_priority']}"),
        ("Daily Capacity", f"{metrics['daily_capacity']}"),
    ]
    html = '<div class="kpi-grid">'
    for label, value in items:
        html += f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div></div>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def _header(metrics: dict[str, Any]) -> None:
    st.title("Priorix")
    st.caption("AI Sales Command Center")
    mode = metrics["llm_mode"]
    st.markdown(
        f"""
        <div>
          <span class="status-chip">CRM: {metrics['crm_count']} Leads</span>
          <span class="status-chip">ML: {metrics['model_name']}</span>
          <span class="status-chip">Agent: LangGraph</span>
          <span class="status-chip">LLM Mode: {mode}</span>
          <span class="status-chip">Daily Sales Capacity: {metrics['daily_capacity']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")


def _set_agent_task_input(task: str) -> None:
    """Callback: update the task box before widgets instantiate on the next run."""
    st.session_state["agent_task_input"] = task


def _safe_run(task: str) -> None:
    st.session_state["last_error"] = None
    try:
        graph, mock_flag = _graph()
        thread_id = new_thread_id()
        report = start_agent_task(graph, task, thread_id=thread_id, force_mock=mock_flag)
        st.session_state["agent_thread_id"] = thread_id
        st.session_state["agent_report"] = report
        st.session_state["pending_approval"] = report.get("pending_approval")
        if report.get("current_lead_id"):
            st.session_state["selected_lead_id"] = report["current_lead_id"]
        payload = report.get("pending_approval") or {}
        st.session_state["edit_action"] = payload.get("recommended_action") or "Follow Up"
        st.session_state["edit_explanation"] = payload.get("explanation") or ""
        st.session_state["edit_message"] = payload.get("outreach_draft") or ""
    except Exception as exc:
        st.session_state["last_error"] = traceback.format_exc() if st.session_state.get("debug") else None
        st.session_state["agent_report"] = None
        st.session_state["pending_approval"] = None
        st.error(_friendly_error(exc))
        if st.session_state.get("debug") and st.session_state.get("last_error"):
            st.code(st.session_state["last_error"])


def _resume(decision: str) -> bool:
    try:
        graph, mock_flag = _graph()
        thread_id = st.session_state.get("agent_thread_id")
        if not thread_id:
            raise RuntimeError("No agent run is waiting for approval.")
        edits = {
            "recommended_action": st.session_state.get("edit_action"),
            "explanation_summary": st.session_state.get("edit_explanation"),
            "outreach_message": st.session_state.get("edit_message"),
        }
        report = resume_agent_task(
            graph,
            thread_id=thread_id,
            force_mock=mock_flag,
            decision=decision,
            edits=edits,
        )
        st.session_state["agent_report"] = report
        st.session_state["pending_approval"] = report.get("pending_approval")
        clear_data_cache()
        st.cache_data.clear()
        return True
    except Exception as exc:
        st.error(_friendly_error(exc))
        if st.session_state.get("debug"):
            st.code(traceback.format_exc())
        return False


def render_trace(report: dict[str, Any] | None) -> None:
    if not report:
        st.info("Run the AI Sales Agent to see the tool trace.")
        return
    pending = report.get("pending_approval")
    for item in report.get("execution_trace") or []:
        waiting = item.get("tool") == "record_agent_recommendation" and pending
        klass = "trace-step trace-wait" if waiting else "trace-step"
        mark = "⏸ Waiting" if waiting else "✓ Completed" if item.get("status") == "completed" else "✗ Error"
        st.markdown(
            f'<div class="{klass}"><strong>{item.get("step")}. {str(item.get("tool")).replace("_", " ").upper()}</strong>'
            f"<br/>{item.get('purpose')} — {mark}</div>",
            unsafe_allow_html=True,
        )
    if pending:
        st.markdown(
            '<div class="trace-step trace-wait"><strong>HUMAN APPROVAL</strong><br/>⏸ Waiting</div>',
            unsafe_allow_html=True,
        )


def _urgency_label(raw: Any) -> str:
    text = str(raw or "").strip().lower()
    return {"high": "High", "medium": "Medium", "low": "Low"}.get(text, text.title() if text else "")


def render_agent_decision(report: dict[str, Any] | None) -> None:
    decision = build_agent_decision(report)
    if not decision:
        return
    is_batch = bool(decision.get("ranked_leads"))
    st.markdown('<div class="section-head">Agent Decision</div>', unsafe_allow_html=True)
    if decision.get("missing"):
        st.warning(decision.get("missing_message") or "That lead was not found.")
    elif is_batch:
        st.subheader("Today's sales priorities")
        st.caption("Capacity 10. Ranking is Module 3; recommended actions are from the existing recommender on this shortlist only.")
    else:
        company = decision.get("company_name") or decision.get("lead_id") or "Lead"
        st.markdown(f'<div class="decision-company">{company}</div>', unsafe_allow_html=True)
        if decision.get("lead_id"):
            st.caption(str(decision["lead_id"]))
        prob = decision.get("conversion_probability")
        score = decision.get("priority_score")
        category = str(decision.get("priority_category") or "")
        prob_text = f"{prob * 100:.1f}%" if isinstance(prob, (int, float)) else "—"
        score_text = f"{score:.2f}" if isinstance(score, (int, float)) else "—"
        cat_class = f"cat-{category}" if category in {"HIGH", "MEDIUM", "LOW"} else ""
        st.markdown(
            f"""
            <div class="decision-kpis">
              <div class="decision-kpi">
                <div class="label">Conversion Probability</div>
                <div class="value">{prob_text}</div>
              </div>
              <div class="decision-kpi">
                <div class="label">Priority Score</div>
                <div class="value">{score_text}</div>
                <div class="{cat_class}">{category or "—"}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-head">Key Signals</div>', unsafe_allow_html=True)
        signals = decision.get("signals") or []
        if signals:
            for item in signals:
                st.write(f"- {item}")
        else:
            st.caption("No structured factors were returned for this run.")

        if decision.get("recommended_action"):
            st.markdown('<div class="section-head">Recommended Action</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="action-hero">{decision["recommended_action"]}</div>', unsafe_allow_html=True)
        if decision.get("urgency"):
            st.markdown('<div class="section-head">Urgency</div>', unsafe_allow_html=True)
            st.write(_urgency_label(decision["urgency"]))
        if decision.get("rationale"):
            st.markdown('<div class="section-head">Rationale</div>', unsafe_allow_html=True)
            st.write(decision["rationale"])
        mail = decision.get("outreach")
        if mail:
            st.markdown('<div class="section-head">Outreach</div>', unsafe_allow_html=True)
            st.markdown(
                '<p class="draft-note">AI-generated draft — human review required. Email is not sent.</p>',
                unsafe_allow_html=True,
            )
            if mail.get("subject"):
                st.write(f"**Subject:** {mail['subject']}")
            st.write(mail.get("message") or "")
            if mail.get("tone"):
                st.caption(f"Tone: {mail['tone']}")

    with st.expander("Technical Details"):
        st.write(
            {
                "model_name": decision.get("model_name"),
                "predicted_class": decision.get("predicted_class"),
                "exact_probability": decision.get("conversion_probability"),
                "deal_value_score": decision.get("deal_value_score"),
                "engagement_score": decision.get("engagement_score"),
                "recency_score": decision.get("recency_score"),
                "priority_score": decision.get("priority_score"),
                "lead_id": decision.get("lead_id"),
                "thread_id": decision.get("thread_id"),
            }
        )
        if decision.get("execution_summary"):
            st.caption("Agent execution summary")
            st.write(decision["execution_summary"])
        if decision.get("final_recommendation"):
            st.caption("Final recommendation payload")
            st.write(decision["final_recommendation"])


def render_approval() -> None:
    pending = st.session_state.get("pending_approval")
    if not pending:
        return
    st.subheader("Human approval required")
    st.caption("AI wants to record this on lead_insights. No email is sent.")
    st.write(f"**Lead:** {pending.get('lead')}")
    st.write(f"**Recommended action:** {pending.get('recommended_action')}")
    st.write("**Explanation**")
    st.write(pending.get("explanation") or "—")
    st.write("**Outreach draft**")
    st.write(pending.get("outreach_draft") or "—")
    st.selectbox("Edit action", list(ALLOWED_ACTIONS), key="edit_action")
    st.text_area("Edit explanation", key="edit_explanation")
    st.text_area("Edit outreach", key="edit_message", height=180)
    c1, c2, c3 = st.columns(3)
    if c1.button("APPROVE", type="primary", use_container_width=True):
        if _resume("APPROVE"):
            st.success("Recommendation recorded on lead_insights.")
            st.rerun()
    if c2.button("EDIT", use_container_width=True):
        if _resume("EDIT"):
            st.success("Edited recommendation recorded.")
            st.rerun()
    if c3.button("CANCEL", use_container_width=True):
        before = count_leads()
        if _resume("CANCEL"):
            st.warning("Cancelled. Insights were not updated.")
            st.caption(f"CRM still has {count_leads()} leads (was {before}).")
            st.rerun()


def _analyze_chart_lead() -> None:
    lead_id = st.session_state.get("cc_selected_lead_id")
    if not lead_id:
        return
    st.session_state["agent_task_input"] = (
        f"Analyze lead {lead_id} and tell me what the salesperson should do next."
    )
    st.session_state["selected_lead_id"] = lead_id
    st.session_state["nav"] = "AI Sales Agent"


def _handoff_prio_to_agent() -> None:
    lead_id = st.session_state.get("prio_selected_lead_id")
    if not lead_id:
        return
    payload = agent_analyze_handoff(lead_id)
    st.session_state["selected_lead_id"] = payload["selected_lead_id"]
    st.session_state["agent_task_input"] = payload["agent_task_input"]
    st.session_state["nav"] = payload["nav"]


def _inspect_cells(kind: str, items: list[tuple[str, str, str]]) -> str:
    inner = []
    for label, value, extra in items:
        inner.append(
            f'<div class="{kind}"><div class="label">{html.escape(label)}</div>'
            f'<div class="value {extra}">{html.escape(value)}</div></div>'
        )
    return "".join(inner)


def _dataframe_selected_lead_id(event: Any, frame: pd.DataFrame) -> str | None:
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")
    if selection is None:
        return None
    rows = getattr(selection, "rows", None)
    if rows is None and isinstance(selection, dict):
        rows = selection.get("rows")
    if not rows:
        return None
    idx = int(rows[0])
    if idx < 0 or idx >= len(frame):
        return None
    return str(frame.iloc[idx]["lead_id"])


def render_command_charts(frame) -> None:
    st.subheader("Priority distribution")
    st.caption("Live Module 3 categories on the current CRM. Counts are not hard-coded.")
    dist = priority_distribution(frame)
    total = int(dist["leads"].sum()) or 1
    pie = dist.copy()
    pie["label"] = [
        f"{row.priority_category}  {int(row.leads)}  ({int(row.leads) / total:.0%})"
        for row in pie.itertuples(index=False)
    ]
    st.vega_lite_chart(
        pie,
        {
            "mark": {"type": "arc", "innerRadius": 0, "stroke": "#0E1117", "strokeWidth": 1},
            "encoding": {
                "theta": {"field": "leads", "type": "quantitative", "stack": True},
                "color": {
                    "field": "label",
                    "type": "nominal",
                    "scale": {
                        "domain": list(pie["label"]),
                        "range": [PRIORITY_COLORS[name] for name in PRIORITY_ORDER],
                    },
                    "legend": {
                        "title": "Priority",
                        "labelColor": "#E6EDF3",
                        "titleColor": "#8B949E",
                    },
                },
                "tooltip": [
                    {"field": "priority_category", "type": "nominal", "title": "Priority"},
                    {"field": "leads", "type": "quantitative", "title": "Leads"},
                ],
            },
            "height": 260,
        },
        use_container_width=True,
    )
    st.subheader("Conversion probability distribution")
    st.caption("Existing Random Forest scores, binned. The model is not retrained.")
    st.altair_chart(conversion_bar_chart(frame), use_container_width=True)
    st.subheader("Conversion vs priority")
    st.caption("Each point is one CRM lead. Click a point to inspect it.")
    event = st.altair_chart(scatter_chart(frame), use_container_width=True, on_select="rerun", key="cc_scatter")
    picked = selected_lead_id_from_event(event)
    if picked:
        st.session_state["cc_selected_lead_id"] = picked
    selected_id = st.session_state.get("cc_selected_lead_id")
    if selected_id:
        match = frame.loc[frame["lead_id"] == selected_id]
        if not match.empty:
            row = match.iloc[0]
            st.write(
                {
                    "Lead ID": row["lead_id"],
                    "Company": row["company_name"],
                    "Conversion probability": f"{float(row['conversion_probability']) * 100:.1f}%",
                    "Priority score": round(float(row["priority_score"]), 2),
                    "Priority category": row["priority_category"],
                }
            )
            st.button("Analyze with AI Agent", on_click=_analyze_chart_lead)


def page_command_center(metrics: dict[str, Any]) -> None:
    st.header("Pipeline overview")
    _kpi_row(metrics)
    render_command_charts(scored_table())
    st.subheader("Today's top 10")
    st.caption("Deterministic Module 3 ranking. Recommended action appears only if already stored.")
    table = top_priorities()
    show = table[
        [
            "rank",
            "lead_id",
            "company_name",
            "industry",
            "conversion_probability",
            "priority_score",
            "priority_category",
            "stored_action",
        ]
    ].rename(columns={"stored_action": "recommended_action"})
    st.dataframe(show, hide_index=True, use_container_width=True)
    if st.button("PREPARE TODAY'S SALES PRIORITIES", type="primary"):
        st.session_state["nav"] = "AI Sales Agent"
        st.session_state["agent_task_input"] = PRESETS["Top 10 Today"]
        _safe_run(PRESETS["Top 10 Today"])
        st.rerun()


def page_prioritization() -> None:
    st.header("Lead prioritization")
    table = scored_table()
    c1, c2, c3 = st.columns(3)
    industry = c1.selectbox("Industry", ["(all)"] + sorted(table["industry"].unique().tolist()))
    location = c2.selectbox("Location", ["(all)"] + sorted(table["location"].unique().tolist()))
    budget = c3.selectbox("Budget", ["(all)"] + sorted(table["budget_level"].unique().tolist()))
    c4, c5, c6 = st.columns(3)
    category = c4.selectbox("Priority", ["(all)", "HIGH", "MEDIUM", "LOW"])
    demo = c5.selectbox("Demo requested", ["(all)", "Yes", "No"])
    dm = c6.selectbox("Decision maker identified", ["(all)", "Yes", "No"])
    min_score = st.slider("Minimum priority score", 0.0, 100.0, 0.0)
    query = st.text_input("Search lead ID or company")
    filtered = filter_leads(
        industry=None if industry == "(all)" else industry,
        location=None if location == "(all)" else location,
        budget_level=None if budget == "(all)" else budget,
        priority_category=None if category == "(all)" else category,
        demo_requested=None if demo == "(all)" else demo == "Yes",
        decision_maker_identified=None if dm == "(all)" else dm == "Yes",
        min_priority=min_score,
        query=query,
    )
    st.caption(f"{len(filtered)} leads match.")
    display = filtered[
        [
            "lead_id",
            "company_name",
            "industry",
            "location",
            "conversion_probability",
            "priority_score",
            "priority_category",
            "demo_requested",
        ]
    ].reset_index(drop=True)
    event = st.dataframe(
        display,
        hide_index=True,
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-row",
        key="prio_lead_table",
    )
    picked = _dataframe_selected_lead_id(event, display)
    if picked:
        st.session_state["prio_selected_lead_id"] = picked
    selected_id = st.session_state.get("prio_selected_lead_id")
    visible = set(display["lead_id"].tolist()) if not display.empty else set()
    if not selected_id or selected_id not in visible:
        st.caption("Select a lead in the table to inspect it.")
        return
    try:
        snap = prioritization_lead_snapshot(selected_id)
    except Exception as exc:
        st.error(_friendly_error(exc))
        return
    st.markdown('<div class="section-head">Lead Details</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="inspect-grid">'
        + _inspect_cells(
            "inspect-field",
            [
                ("Lead ID", str(snap["lead_id"]), ""),
                ("Company", str(snap["company_name"]), ""),
                ("Industry", str(snap["industry"]), ""),
                ("Location", str(snap["location"]), ""),
                ("Budget", str(snap["budget_level"]).title(), ""),
            ],
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-head">AI Prioritization</div>', unsafe_allow_html=True)
    category = str(snap["priority_category"])
    st.markdown(
        '<div class="inspect-metrics">'
        + _inspect_cells(
            "inspect-metric",
            [
                ("Priority Score", f"{float(snap['priority_score']):.2f}", ""),
                ("Priority Category", category, f"cat-{html.escape(category)}"),
                (
                    "Conversion Probability",
                    f"{float(snap['conversion_probability']) * 100:.1f}%",
                    "",
                ),
                ("Engagement Score", f"{float(snap['engagement_score']):.2f}", ""),
                ("Recency Score", f"{float(snap['recency_score']):.2f}", ""),
            ],
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-head">Recommended Action</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="action-hero">{html.escape(str(snap["recommended_action"]))}</div>', unsafe_allow_html=True)
    st.button("Analyze with Agent", type="primary", on_click=_handoff_prio_to_agent)


def page_analysis() -> None:
    st.header("Lead analysis")
    table = scored_table()
    ids = table["lead_id"].tolist()
    jump = st.text_input("Search lead ID or company")
    if jump.strip():
        matches = filter_leads(query=jump)
        if matches.empty:
            st.error(f"No lead matched “{jump.strip()}”.")
            return
        ids = matches["lead_id"].tolist()
    current = st.session_state.get("selected_lead_id") or "LD-0027"
    if current not in ids:
        current = ids[0]
    selected = st.selectbox("Lead", ids, index=ids.index(current))
    st.session_state["selected_lead_id"] = selected
    try:
        detail = lead_detail(selected)
    except Exception as exc:
        st.error(_friendly_error(exc))
        return
    facts = detail["facts"]
    row = detail["row"]
    pred = detail["prediction"]
    st.subheader(facts["company_name"])
    st.caption(_badge(str(row["priority_category"])))
    left, right = st.columns(2)
    with left:
        st.markdown("**Company information**")
        st.write(
            {
                "Company": facts["company_name"],
                "Industry": facts["industry"],
                "Location": facts["location"],
                "Company size": facts["company_size"],
                "Annual revenue (cr)": facts["annual_revenue_cr"],
                "Budget": facts["budget_level"],
                "Decision maker identified": facts["decision_maker_identified"],
            }
        )
        st.markdown("**Engagement**")
        st.write(
            {
                "Website visits": facts["website_visits"],
                "Emails sent": facts["emails_sent"],
                "Emails opened": facts["emails_opened"],
                "Open rate": facts["email_open_rate"],
                "Previous calls": facts["previous_calls"],
                "Demo requested": facts["demo_requested"],
                "Days since last contact": facts["days_since_last_contact"],
            }
        )
    with right:
        st.markdown("**Model output**")
        st.write(
            {
                "Conversion probability": pred["probability"],
                "Predicted class": pred["predicted_class"],
                "Model name": pred["model_name"],
            }
        )
        st.markdown("**Priority output**")
        st.write(
            {
                "Priority score": row["priority_score"],
                "Priority category": row["priority_category"],
                "Deal value score": row["deal_value_score"],
                "Engagement score": row["engagement_score"],
                "Recency score": row["recency_score"],
            }
        )
        st.markdown("**Why this lead? (structured factors)**")
        for factor in row["priority_factors"] or ["No structured factors"]:
            st.write(f"- {factor}")
    lead = get_lead_by_id(selected)
    a, b, c = st.columns(3)
    if a.button("Ask AI to Explain", use_container_width=True):
        try:
            st.session_state["explanation"] = explain_lead(lead).to_dict()
        except Exception as exc:
            st.error(_friendly_error(exc))
    if b.button("Get Recommended Action", use_container_width=True):
        try:
            st.session_state["recommendation"] = recommend_action(lead).to_dict()
        except Exception as exc:
            st.error(_friendly_error(exc))
    if c.button("Generate Outreach", use_container_width=True):
        try:
            st.session_state["outreach"] = generate_outreach(lead).to_dict()
        except Exception as exc:
            st.error(_friendly_error(exc))
    if st.session_state.get("explanation"):
        st.subheader("AI explanation")
        st.write(st.session_state["explanation"]["summary"])
        st.write("**Key factors**")
        for item in st.session_state["explanation"]["key_factors"]:
            st.write(f"- {item}")
        st.write("**Caveats**")
        for item in st.session_state["explanation"]["caveats"]:
            st.write(f"- {item}")
    if st.session_state.get("recommendation"):
        rec = st.session_state["recommendation"]
        st.subheader("Recommended action")
        st.write(f"**{rec['recommended_action']}** · urgency {rec['urgency']} · confidence {rec['confidence']}")
        st.write(rec["rationale"])
    if st.session_state.get("outreach"):
        mail = st.session_state["outreach"]
        st.subheader("Outreach draft")
        st.markdown('<p class="draft-note">AI-generated draft — human review required. Email is not sent.</p>', unsafe_allow_html=True)
        st.write(f"**Subject:** {mail['subject']}")
        st.write(mail["message"])
        st.caption(f"Tone: {mail['tone']}")
    if st.button("Ask the AI Sales Agent about this lead"):
        task = f"Analyze lead {selected} and tell me what the salesperson should do next."
        st.session_state["agent_task_input"] = task
        st.session_state["nav"] = "AI Sales Agent"
        st.rerun()


def page_agent() -> None:
    st.header("AI Sales Agent")
    st.caption("LangGraph orchestrates Modules 1–4. This page does not implement a second agent.")
    st.text_area("Task", key="agent_task_input", height=90)
    d1, d2, d3, d4 = st.columns(4)
    if d1.button(
        "Analyze LD-0027",
        on_click=_set_agent_task_input,
        args=(PRESETS["Analyze LD-0027"],),
    ):
        _safe_run(st.session_state["agent_task_input"])
        st.rerun()
    if d2.button(
        "Prepare LD-0013",
        on_click=_set_agent_task_input,
        args=(PRESETS["Prepare LD-0013"],),
    ):
        _safe_run(st.session_state["agent_task_input"])
        st.rerun()
    if d3.button(
        "Top 10 Today",
        on_click=_set_agent_task_input,
        args=(PRESETS["Top 10 Today"],),
    ):
        _safe_run(st.session_state["agent_task_input"])
        st.rerun()
    if d4.button("Run AI Sales Agent", type="primary"):
        _safe_run(st.session_state["agent_task_input"])
        st.rerun()
    if st.session_state.get("last_error") and st.session_state.get("debug"):
        st.code(st.session_state["last_error"])
    render_trace(st.session_state.get("agent_report"))
    render_agent_decision(st.session_state.get("agent_report"))
    render_approval()
    report = st.session_state.get("agent_report") or {}
    results = report.get("tool_results") or []
    ranked = next((item["result"] for item in results if item.get("tool") == "rank_top_leads"), None)
    if ranked and ranked.get("leads"):
        st.subheader("Today's sales capacity: 10")
        st.caption("Shortlist from deterministic rank_top_leads; actions from recommend_action on that shortlist only.")
        recs = {
            item["args"].get("lead_id"): item["result"].get("recommended_action")
            for item in results
            if item.get("tool") == "recommend_action"
        }
        rows = []
        for index, lead in enumerate(ranked["leads"], start=1):
            rows.append(
                {
                    "rank": index,
                    "lead": lead.get("lead_id"),
                    "company": lead.get("company_name"),
                    "priority": lead.get("priority_score"),
                    "conversion": lead.get("conversion_probability"),
                    "recommended_action": recs.get(lead.get("lead_id"), "—"),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def page_demo() -> None:
    st.header("Classroom demo")
    st.write(
        "These presets call the real LangGraph agent on the synthetic CRM. "
        "Cursor is not the sales agent — this graph is."
    )
    c1, c2, c3 = st.columns(3)
    if c1.button("Analyze LD-0027", type="primary", use_container_width=True):
        st.session_state["nav"] = "AI Sales Agent"
        _safe_run(PRESETS["Analyze LD-0027"])
        st.rerun()
    if c2.button("Top 10 Today", use_container_width=True):
        st.session_state["nav"] = "AI Sales Agent"
        _safe_run(PRESETS["Top 10 Today"])
        st.rerun()
    if c3.button("Prepare LD-0013", use_container_width=True):
        st.session_state["nav"] = "AI Sales Agent"
        _safe_run(PRESETS["Prepare LD-0013"])
        st.rerun()
    render_trace(st.session_state.get("agent_report"))
    render_agent_decision(st.session_state.get("agent_report"))
    render_approval()


def main() -> None:
    st.set_page_config(page_title="Priorix", layout="wide")
    _inject_css()
    _init_state()
    try:
        ensure_crm()
        metrics = kpis()
    except Exception as exc:
        st.error(_friendly_error(exc))
        if st.session_state.get("debug"):
            st.code(traceback.format_exc())
        return

    with st.sidebar:
        st.markdown("**Navigate**")
        st.session_state["nav"] = st.radio("Section", NAV, index=NAV.index(st.session_state["nav"]), label_visibility="collapsed")
        st.divider()
        st.markdown("**Demo**")
        if st.button("Analyze LD-0027", use_container_width=True):
            st.session_state["nav"] = "Demo / Trace"
            _safe_run(PRESETS["Analyze LD-0027"])
            st.rerun()
        if st.button("Top 10 Today", use_container_width=True):
            st.session_state["nav"] = "Demo / Trace"
            _safe_run(PRESETS["Top 10 Today"])
            st.rerun()
        if st.button("Prepare LD-0013", use_container_width=True):
            st.session_state["nav"] = "Demo / Trace"
            _safe_run(PRESETS["Prepare LD-0013"])
            st.rerun()
        st.divider()
        st.session_state["debug"] = st.checkbox("Developer debug", value=st.session_state["debug"])
        st.caption(f"CRM rows: {metrics['crm_count']} · capacity {DEFAULT_DAILY_CAPACITY}")

    _header(metrics)
    page = st.session_state["nav"]
    try:
        if page == "Command Center":
            page_command_center(metrics)
        elif page == "Lead Prioritization":
            page_prioritization()
        elif page == "Lead Analysis":
            page_analysis()
        elif page == "AI Sales Agent":
            page_agent()
        elif page == "CRM Management":
            page_crm()
        else:
            page_demo()
    except Exception as exc:
        st.error(_friendly_error(exc))
        if st.session_state.get("debug"):
            st.code(traceback.format_exc())
