"""Command Center chart data. Uses scored_table (Module 2 + 3), no extra scoring."""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd

from dashboard.data import scored_table

PRIORITY_ORDER = ("HIGH", "MEDIUM", "LOW")
PRIORITY_COLORS = {"HIGH": "#F85149", "MEDIUM": "#D29922", "LOW": "#8B949E"}
PROB_BIN_LABELS = ("0–20%", "20–40%", "40–60%", "60–80%", "80–100%")
PROB_BIN_EDGES = (0.0, 20.0, 40.0, 60.0, 80.0, 100.0001)


def chart_source(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    table = scored_table() if frame is None else frame
    out = table.copy()
    out["conversion_pct"] = (out["conversion_probability"] * 100).clip(0, 100)
    return out


def priority_distribution(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    table = chart_source(frame)
    counts = (
        table["priority_category"].value_counts().reindex(PRIORITY_ORDER).fillna(0).astype(int)
    )
    return pd.DataFrame(
        {"priority_category": list(PRIORITY_ORDER), "leads": [int(counts[name]) for name in PRIORITY_ORDER]}
    )


def conversion_histogram(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    table = chart_source(frame)
    buckets = pd.cut(
        table["conversion_pct"],
        bins=list(PROB_BIN_EDGES),
        labels=list(PROB_BIN_LABELS),
        include_lowest=True,
        right=False,
    )
    counts = buckets.value_counts().reindex(PROB_BIN_LABELS).fillna(0).astype(int)
    return pd.DataFrame({"bucket": list(PROB_BIN_LABELS), "leads": [int(counts[label]) for label in PROB_BIN_LABELS]})


def scatter_points(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    table = chart_source(frame)
    cols = [
        "lead_id",
        "company_name",
        "conversion_pct",
        "priority_score",
        "priority_category",
    ]
    return table[cols].copy()


def priority_bar_chart(frame: pd.DataFrame | None = None) -> alt.Chart:
    data = priority_distribution(frame)
    total = int(data["leads"].sum()) or 1
    data = data.copy()
    data["slice_label"] = [
        f"{row.priority_category}  {int(row.leads)}  ({int(row.leads) / total:.0%})"
        for row in data.itertuples(index=False)
    ]
    return (
        alt.Chart(data)
        .mark_arc(stroke="#0E1117", strokeWidth=1)
        .encode(
            theta=alt.Theta("leads:Q", stack=True),
            color=alt.Color(
                "slice_label:N",
                sort=list(data["slice_label"]),
                scale=alt.Scale(
                    domain=list(data["slice_label"]),
                    range=[PRIORITY_COLORS[name] for name in PRIORITY_ORDER],
                ),
                legend=alt.Legend(title="Priority", labelColor="#E6EDF3", titleColor="#8B949E"),
            ),
            tooltip=[
                alt.Tooltip("priority_category:N", title="Priority"),
                alt.Tooltip("leads:Q", title="Leads"),
            ],
        )
        .properties(height=260)
    )


def conversion_bar_chart(frame: pd.DataFrame | None = None) -> alt.Chart:
    data = conversion_histogram(frame)
    return (
        alt.Chart(data)
        .mark_bar(size=42, color="#C9A227", cornerRadiusEnd=4)
        .encode(
            x=alt.X("bucket:N", sort=list(PROB_BIN_LABELS), title="Conversion probability"),
            y=alt.Y("leads:Q", title="Leads"),
            tooltip=["bucket", "leads"],
        )
        .properties(height=260)
    )


def scatter_chart(frame: pd.DataFrame | None = None) -> alt.Chart:
    data = scatter_points(frame)
    pick = alt.selection_point(name="point_selection", fields=["lead_id"])
    return (
        alt.Chart(data)
        .mark_circle(size=55)
        .encode(
            x=alt.X("conversion_pct:Q", title="Conversion Probability (%)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("priority_score:Q", title="Priority Score", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "priority_category:N",
                scale=alt.Scale(
                    domain=list(PRIORITY_ORDER),
                    range=[PRIORITY_COLORS[name] for name in PRIORITY_ORDER],
                ),
                title="Priority",
            ),
            tooltip=[
                alt.Tooltip("lead_id:N", title="Lead ID"),
                alt.Tooltip("company_name:N", title="Company"),
                alt.Tooltip("conversion_pct:Q", title="Conversion Probability", format=".1f"),
                alt.Tooltip("priority_score:Q", title="Priority Score", format=".2f"),
                alt.Tooltip("priority_category:N", title="Priority Category"),
            ],
            opacity=alt.condition(pick, alt.value(1), alt.value(0.45)),
        )
        .add_params(pick)
        .properties(height=360)
        .interactive()
    )


def selected_lead_id_from_event(event: Any) -> str | None:
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")
    if selection is None:
        return None
    points = None
    if hasattr(selection, "point_selection"):
        points = selection.point_selection
    elif isinstance(selection, dict):
        points = selection.get("point_selection") or selection.get("points")
    if not points:
        return None
    if isinstance(points, list) and points:
        first = points[0]
        if isinstance(first, dict):
            lead_id = first.get("lead_id")
            return str(lead_id) if lead_id else None
    return None
