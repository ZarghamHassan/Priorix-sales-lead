"""CRM Management page. Persistence and scoring live in src/crm_ops and Modules 1–4."""

from __future__ import annotations

from typing import Any, Mapping, MutableMapping

import pandas as pd
import streamlit as st

from dashboard.data import clear_data_cache, filter_leads, scored_table
from database.database import count_leads, get_lead_by_id
from src.config import REFERENCE_DATE, Lead
from src.crm_ops import add_lead, confirm_delete, edit_lead, reset_demo_data, score_lead
from src.data_cleaning import VALID_BUDGET_LEVELS, VALID_INDUSTRIES, LeadValidationError
from src.data_generator import LOCATIONS
from src.llm.service import explain_lead, generate_outreach, recommend_action

CRM_MODES = ("browse", "add", "edit", "delete", "reset")

BROWSE_SECTIONS = ("actions", "filters", "table", "selected", "recalculate")
ADD_SECTIONS = ("add_form", "back")
EDIT_SECTIONS = ("edit_form", "back")
DELETE_SECTIONS = ("delete_confirm", "back")
RESET_SECTIONS = ("reset_confirm", "back")


def crm_ui_sections(mode: str) -> tuple[str, ...]:
    """Which UI blocks a mode may render. Used by tests and as the layout contract."""
    mapping = {
        "browse": BROWSE_SECTIONS,
        "add": ADD_SECTIONS,
        "edit": EDIT_SECTIONS,
        "delete": DELETE_SECTIONS,
        "reset": RESET_SECTIONS,
    }
    return mapping[mode]


def ensure_crm_mode(session: MutableMapping[str, Any]) -> str:
    mode = session.get("crm_mode") or "browse"
    if mode not in CRM_MODES:
        mode = "browse"
        session["crm_mode"] = mode
    if "crm_mode" not in session:
        session["crm_mode"] = "browse"
        mode = "browse"
    return str(session["crm_mode"])


def apply_crm_mode(session: MutableMapping[str, Any], mode: str, *, discard_form: bool = False) -> None:
    if mode not in CRM_MODES:
        raise ValueError(f"Unknown CRM mode {mode!r}")
    session["crm_mode"] = mode
    if discard_form:
        session["crm_form_nonce"] = int(session.get("crm_form_nonce") or 0) + 1


def _set_crm_mode(mode: str) -> None:
    apply_crm_mode(st.session_state, mode, discard_form=(mode == "browse"))


def _sync_crm_selection() -> None:
    picked = st.session_state.get("crm_selected_box")
    if picked:
        st.session_state["selected_lead_id"] = picked


def _bool_label(value: bool) -> str:
    return "Yes" if value else "No"


def _lead_form_values(defaults: Mapping[str, Any]) -> dict[str, Any]:
    industries = sorted(VALID_INDUSTRIES)
    locations = list(LOCATIONS)
    budgets = sorted(VALID_BUDGET_LEVELS)
    company = st.text_input("Company Name", value=str(defaults["company_name"]))
    industry = st.selectbox(
        "Industry",
        industries,
        index=max(0, industries.index(defaults["industry"]) if defaults["industry"] in industries else 0),
    )
    location = st.selectbox(
        "Location",
        locations,
        index=max(0, locations.index(defaults["location"]) if defaults["location"] in locations else 0),
    )
    size = st.number_input("Company Size", min_value=0, step=1, value=int(defaults["company_size"]))
    revenue = st.number_input(
        "Annual Revenue (Cr)",
        min_value=0.0,
        step=0.1,
        value=float(defaults["annual_revenue_cr"]),
    )
    visits = st.number_input("Website Visits", min_value=0, step=1, value=int(defaults["website_visits"]))
    sent = st.number_input("Emails Sent", min_value=0, step=1, value=int(defaults["emails_sent"]))
    opened = st.number_input("Emails Opened", min_value=0, step=1, value=int(defaults["emails_opened"]))
    calls = st.number_input("Previous Calls", min_value=0, step=1, value=int(defaults["previous_calls"]))
    demo = st.selectbox("Demo Requested", ["Yes", "No"], index=0 if defaults["demo_requested"] else 1)
    budget = st.selectbox(
        "Budget Level",
        budgets,
        index=max(0, budgets.index(str(defaults["budget_level"])) if str(defaults["budget_level"]) in budgets else 0),
    )
    dm = st.selectbox(
        "Decision Maker Identified",
        ["Yes", "No"],
        index=0 if defaults["decision_maker_identified"] else 1,
    )
    recency = st.number_input(
        "Days Since Last Contact",
        min_value=0,
        step=1,
        value=int(defaults["days_since_last_contact"]),
    )
    prev = st.selectbox(
        "Previous Conversion",
        ["Yes", "No"],
        index=0 if defaults["previous_conversion"] else 1,
    )
    created = st.date_input(
        "Lead Created Date",
        value=defaults["lead_created_date"],
        max_value=REFERENCE_DATE,
    )
    return {
        "company_name": company,
        "industry": industry,
        "location": location,
        "company_size": int(size),
        "annual_revenue_cr": float(revenue),
        "website_visits": int(visits),
        "emails_sent": int(sent),
        "emails_opened": int(opened),
        "previous_calls": int(calls),
        "demo_requested": demo == "Yes",
        "budget_level": budget,
        "decision_maker_identified": dm == "Yes",
        "days_since_last_contact": int(recency),
        "previous_conversion": prev == "Yes",
        "lead_created_date": created,
    }


def _default_add() -> dict[str, Any]:
    return {
        "company_name": "",
        "industry": "SaaS",
        "location": LOCATIONS[0],
        "company_size": 50,
        "annual_revenue_cr": 25.0,
        "website_visits": 5,
        "emails_sent": 4,
        "emails_opened": 2,
        "previous_calls": 1,
        "demo_requested": False,
        "budget_level": "medium",
        "decision_maker_identified": False,
        "days_since_last_contact": 0,
        "previous_conversion": False,
        "lead_created_date": REFERENCE_DATE,
    }


def _show_score(title: str, payload: dict[str, Any] | None) -> None:
    st.markdown(f"**{title}**")
    if not payload:
        st.caption("No score yet. Recalculate AI to run Modules 2 and 3.")
        return
    st.write(
        {
            "Conversion Probability": f"{payload['conversion_probability'] * 100:.1f}%",
            "Predicted Class": payload["predicted_class"],
            "Priority Score": round(payload["priority_score"], 2),
            "Priority Category": payload["priority_category"],
            "Deal Value Score": round(payload["deal_value_score"], 2),
            "Engagement Score": round(payload["engagement_score"], 2),
            "Recency Score": round(payload["recency_score"], 2),
        }
    )
    st.caption(payload.get("source", ""))


def _selected_lead() -> Lead | None:
    lead_id = st.session_state.get("selected_lead_id") or "LD-0027"
    return get_lead_by_id(str(lead_id))


def _back_row() -> None:
    st.button("← Back to CRM", on_click=_set_crm_mode, args=("browse",))


def _lead_card(lead: Lead) -> None:
    st.write(
        {
            "Lead ID": lead.lead_id,
            "Company": lead.company_name,
            "Industry": lead.industry,
            "Location": lead.location,
            "Company size": lead.company_size,
            "Annual revenue (cr)": lead.annual_revenue_cr,
            "Website visits": lead.website_visits,
            "Emails sent": lead.emails_sent,
            "Emails opened": lead.emails_opened,
            "Previous calls": lead.previous_calls,
            "Demo requested": _bool_label(lead.demo_requested),
            "Budget": lead.budget_level,
            "Decision maker identified": _bool_label(lead.decision_maker_identified),
            "Days since last contact": lead.days_since_last_contact,
            "Previous conversion": _bool_label(lead.previous_conversion),
            "Lead created": lead.lead_created_date.isoformat(),
        }
    )


def render_browse() -> None:
    st.header("CRM Management")
    st.caption("SQLite `database/crm.db` is the only CRM. Adding or editing a lead does not retrain the model.")
    a, b, c, d = st.columns(4)
    a.button("Add Lead", on_click=_set_crm_mode, args=("add",), use_container_width=True)
    b.button("Edit Lead", on_click=_set_crm_mode, args=("edit",), use_container_width=True)
    c.button("Delete Lead", on_click=_set_crm_mode, args=("delete",), use_container_width=True)
    d.button("Reset Demo Data", on_click=_set_crm_mode, args=("reset",), use_container_width=True)

    table = scored_table()
    st.subheader("Search / filters")
    f1, f2, f3 = st.columns(3)
    industry = f1.selectbox("Industry", ["(all)"] + sorted(table["industry"].unique().tolist()), key="crm_filter_industry")
    location = f2.selectbox("Location", ["(all)"] + sorted(table["location"].unique().tolist()), key="crm_filter_location")
    budget = f3.selectbox("Budget", ["(all)"] + sorted(table["budget_level"].unique().tolist()), key="crm_filter_budget")
    f4, f5 = st.columns(2)
    category = f4.selectbox("Priority", ["(all)", "HIGH", "MEDIUM", "LOW"], key="crm_filter_priority")
    query = f5.text_input("Search lead ID or company", key="crm_filter_query")
    filtered = filter_leads(
        industry=None if industry == "(all)" else industry,
        location=None if location == "(all)" else location,
        budget_level=None if budget == "(all)" else budget,
        priority_category=None if category == "(all)" else category,
        query=query,
    )
    st.caption(f"{len(filtered)} of {count_leads()} CRM leads.")
    show_cols = [
        "lead_id",
        "company_name",
        "industry",
        "location",
        "budget_level",
        "priority_score",
        "priority_category",
        "conversion_probability",
    ]
    st.dataframe(
        filtered[show_cols] if not filtered.empty else pd.DataFrame(columns=show_cols),
        hide_index=True,
        use_container_width=True,
    )

    ids = filtered["lead_id"].tolist() if not filtered.empty else table["lead_id"].tolist()
    current = st.session_state.get("selected_lead_id") or "LD-0027"
    if current not in ids and ids:
        current = ids[0]
    selected = st.selectbox(
        "Selected lead",
        ids,
        index=ids.index(current) if current in ids else 0,
        key="crm_selected_box",
        on_change=_sync_crm_selection,
    )
    lead = get_lead_by_id(selected)
    if lead is None:
        st.error("That lead is not in the CRM.")
        return
    st.subheader("Selected lead")
    _lead_card(lead)

    st.subheader("Recalculate AI")
    st.caption("Uses the saved Random Forest and the Module 3 priority engine. The model is not retrained.")
    if st.button("Recalculate AI", type="primary"):
        try:
            previous = st.session_state.get("crm_score")
            result = score_lead(lead.lead_id)
            st.session_state["crm_score_before"] = previous
            st.session_state["crm_score"] = result
            clear_data_cache()
        except Exception as exc:
            st.error(str(exc))

    before = st.session_state.get("crm_score_before")
    after = st.session_state.get("crm_score")
    cols = st.columns(2)
    with cols[0]:
        _show_score("BEFORE", before if after else None)
    with cols[1]:
        _show_score("AFTER" if before and after else "CURRENT", after)

    g1, g2, g3 = st.columns(3)
    if g1.button("Ask AI to Explain"):
        try:
            st.session_state["crm_explanation"] = explain_lead(lead).to_dict()
        except Exception as exc:
            st.error(str(exc))
    if g2.button("Get Recommended Action"):
        try:
            st.session_state["crm_recommendation"] = recommend_action(lead).to_dict()
        except Exception as exc:
            st.error(str(exc))
    if g3.button("Generate Outreach"):
        try:
            st.session_state["crm_outreach"] = generate_outreach(lead).to_dict()
        except Exception as exc:
            st.error(str(exc))

    if st.session_state.get("crm_explanation"):
        st.write(st.session_state["crm_explanation"]["summary"])
    if st.session_state.get("crm_recommendation"):
        rec = st.session_state["crm_recommendation"]
        st.write(f"**{rec['recommended_action']}** · {rec['rationale']}")
    if st.session_state.get("crm_outreach"):
        mail = st.session_state["crm_outreach"]
        st.markdown("AI-generated draft — human review required.")
        st.write(f"**{mail['subject']}**")
        st.write(mail["message"])


def render_add() -> None:
    st.header("ADD NEW LEAD")
    st.caption("Lead ID is generated automatically. The trained model is not retrained.")
    _back_row()
    nonce = st.session_state.get("crm_form_nonce", 0)
    with st.form(f"crm_add_form_{nonce}"):
        values = _lead_form_values(_default_add())
        submitted = st.form_submit_button("Add Lead", type="primary")
    cancel = st.button("Cancel", on_click=_set_crm_mode, args=("browse",))
    if cancel:
        return
    if submitted:
        try:
            created = add_lead(values)
            clear_data_cache()
            st.session_state["selected_lead_id"] = created.lead_id
            st.session_state["crm_flash"] = f"Added {created.lead_id} · {created.company_name}."
            apply_crm_mode(st.session_state, "browse", discard_form=True)
            st.rerun()
        except LeadValidationError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(str(exc))


def render_edit() -> None:
    st.header("EDIT LEAD")
    _back_row()
    lead = _selected_lead()
    if lead is None:
        st.error("Select a lead in Browse first.")
        return
    st.write(f"**{lead.lead_id}** · {lead.company_name}")
    nonce = st.session_state.get("crm_form_nonce", 0)
    with st.form(f"crm_edit_form_{lead.lead_id}_{nonce}"):
        values = _lead_form_values(
            {
                "company_name": lead.company_name,
                "industry": lead.industry,
                "location": lead.location,
                "company_size": lead.company_size,
                "annual_revenue_cr": lead.annual_revenue_cr,
                "website_visits": lead.website_visits,
                "emails_sent": lead.emails_sent,
                "emails_opened": lead.emails_opened,
                "previous_calls": lead.previous_calls,
                "demo_requested": lead.demo_requested,
                "budget_level": lead.budget_level,
                "decision_maker_identified": lead.decision_maker_identified,
                "days_since_last_contact": lead.days_since_last_contact,
                "previous_conversion": lead.previous_conversion,
                "lead_created_date": lead.lead_created_date,
            }
        )
        saved = st.form_submit_button("Save Changes", type="primary")
    st.button("Cancel", on_click=_set_crm_mode, args=("browse",))
    if saved:
        try:
            edit_lead(lead.lead_id, values)
            clear_data_cache()
            st.session_state["selected_lead_id"] = lead.lead_id
            st.session_state["crm_flash"] = f"Updated {lead.lead_id}. Previous AI scores for this lead were cleared."
            st.session_state["crm_score_before"] = st.session_state.get("crm_score")
            st.session_state["crm_score"] = None
            apply_crm_mode(st.session_state, "browse", discard_form=True)
            st.rerun()
        except LeadValidationError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(str(exc))


def render_delete() -> None:
    st.header("DELETE LEAD")
    _back_row()
    lead = _selected_lead()
    if lead is None:
        st.error("Select a lead in Browse first.")
        return
    st.write(f"**Lead:** {lead.lead_id}")
    st.write(f"**Company:** {lead.company_name}")
    st.warning("This will permanently remove this lead and its associated insights.")
    d1, d2 = st.columns(2)
    if d1.button("Confirm Delete", type="primary", use_container_width=True):
        confirm_delete(lead.lead_id, True)
        clear_data_cache()
        st.session_state["crm_flash"] = f"Deleted {lead.lead_id}."
        st.session_state["crm_score"] = None
        st.session_state["crm_score_before"] = None
        if st.session_state.get("selected_lead_id") == lead.lead_id:
            st.session_state["selected_lead_id"] = "LD-0027"
        apply_crm_mode(st.session_state, "browse", discard_form=True)
        st.rerun()
    d2.button("Cancel", on_click=_set_crm_mode, args=("browse",), use_container_width=True)


def render_reset() -> None:
    st.header("RESET DEMO DATA")
    _back_row()
    st.warning(
        "This will restore the original seed-42 500-lead dataset. "
        "Any CRM changes made during the demo will be removed."
    )
    r1, r2 = st.columns(2)
    if r1.button("Reset Demo Data", type="primary", use_container_width=True):
        total = reset_demo_data()
        clear_data_cache()
        st.session_state["crm_score"] = None
        st.session_state["crm_score_before"] = None
        st.session_state["selected_lead_id"] = "LD-0027"
        st.session_state["crm_flash"] = f"Demo CRM restored: {total} leads."
        apply_crm_mode(st.session_state, "browse", discard_form=True)
        st.rerun()
    r2.button("Cancel", on_click=_set_crm_mode, args=("browse",), use_container_width=True)


def page_crm() -> None:
    mode = ensure_crm_mode(st.session_state)
    flash = st.session_state.pop("crm_flash", None)
    if flash:
        st.success(flash)
    if mode == "browse":
        render_browse()
    elif mode == "add":
        render_add()
    elif mode == "edit":
        render_edit()
    elif mode == "delete":
        render_delete()
    elif mode == "reset":
        render_reset()
    else:
        apply_crm_mode(st.session_state, "browse")
        render_browse()
