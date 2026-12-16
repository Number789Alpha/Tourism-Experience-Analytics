"""Module 5: Visit Mode Analytics (Business, Couples, Family, Friends, Solo)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics.tourism_analysis import analyze_visit_modes
from components.charts import (
    render_bar_chart,
    render_data_table,
    render_donut_chart,
    render_heatmap_matrix,
    render_line_chart,
)
from components.kpi_cards import render_kpi_grid, render_page_header
from components.theme import HEATMAP_WARM
from utils.formatting import fmt_float, fmt_int, fmt_pct


def render(df: pd.DataFrame, filter_desc: str) -> None:
    render_page_header(
        "Visit Mode Analytics",
        f"Behavioral and preference breakdown across Business, Couples, Family, Friends, and Solo travelers. Scope: {filter_desc}",
        badge="Travel Party Intelligence",
        about=(
            "This page compares travel modes (Couples, Family, Friends, Solo, Business) across volume share, satisfaction levels, "
            "yearly/seasonal dynamics, and attraction category affinity to guide segment-specific marketing and amenities."
        ),
    )

    if df.empty:
        st.warning("No visit-mode records match the active filters.")
        return

    vm = analyze_visit_modes(df)
    summary = vm["summary"]
    top_mode = summary.iloc[0]
    best_rated_mode = summary.sort_values("avg_rating", ascending=False).iloc[0]

    render_kpi_grid(
        [
            {"label": "Active Visit Modes", "value": fmt_int(len(summary)), "sub": "Business, Couples, Family, Friends, Solo"},
            {"label": "Largest Visit Mode", "value": top_mode["VisitModeName"], "sub": f"{fmt_pct(top_mode['share_pct'])} ({fmt_int(top_mode['visits'])} visits)", "tone": "info"},
            {"label": "Highest Rated Mode", "value": best_rated_mode["VisitModeName"], "sub": f"Avg {fmt_float(best_rated_mode['avg_rating'])}★", "tone": "ok"},
            {"label": "Satisfaction Spread", "value": f"{summary['avg_rating'].min():.2f}–{summary['avg_rating'].max():.2f}★", "sub": "Across visitor party types"},
        ],
        cols_per_row=4,
    )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        render_donut_chart(
            summary,
            names="VisitModeName",
            values="visits",
            title="Visit Mode Volume Share",
            insight=f"{top_mode['VisitModeName']} trips account for {top_mode['share_pct']:.1f}% of all visits, dominating leisure demand over Business ({summary.iloc[-1]['share_pct']:.1f}%).",
        )
    with c2:
        render_bar_chart(
            summary.sort_values("avg_rating", ascending=False),
            x="VisitModeName",
            y="avg_rating",
            title="Average Rating by Visit Mode",
            text_auto=".2f",
            insight=f"{best_rated_mode['VisitModeName']} travelers report the highest mean satisfaction ({best_rated_mode['avg_rating']:.2f}★).",
        )

    c3, c4 = st.columns(2)
    with c3:
        render_line_chart(
            vm["by_year"],
            x="VisitYear",
            y="visits",
            color="VisitModeName",
            title="Visit Mode Volume Trends Over Time",
            insight="Tracks how each travel party segment rose through 2016 and contracted sharply during 2020–2022.",
        )
    with c4:
        render_line_chart(
            vm["by_month"],
            x="MonthName",
            y="visits",
            color="VisitModeName",
            title="Seasonal Visit Mode Patterns (By Month)",
            insight="Reveals month-to-month seasonality per travel mode—for example, summer and holiday surges among Family and Couples trips.",
        )

    piv_cat = vm["by_category"].pivot_table(index="AttractionType", columns="VisitModeName", values="mode_share_pct", fill_value=0)
    render_heatmap_matrix(
        piv_cat,
        title="Visit Mode × Attraction Category Share (%) Affinity Matrix",
        color_scale=HEATMAP_WARM,
        height=460,
        text_auto=".1f",
        insight="Each column shows how a visit mode distributes its visits across attraction categories—brighter cells pinpoint natural segment-product pairings.",
    )

    sel_mode = st.selectbox("Inspect Top Attractions Preferred by Visit Mode", summary["VisitModeName"].tolist(), key="vm_inspect")
    mode_attr = vm["by_attraction"][vm["by_attraction"]["VisitModeName"] == sel_mode].sort_values("visits", ascending=False)
    render_bar_chart(
        mode_attr.head(10),
        x="Attraction",
        y="visits",
        title=f"Top 10 Attractions Visited by '{sel_mode}' Travelers",
        horizontal=True,
        height=370,
        insight=f"Lists the top 10 destinations favored by '{sel_mode}' travelers, led by '{mode_attr.iloc[0]['Attraction']}' ({int(mode_attr.iloc[0]['visits']):,} visits)." if not mode_attr.empty else None,
    )

    render_data_table(summary, title="Visit Mode Performance Summary", download_filename="visit_mode_summary.csv", key_prefix="vm_tbl")
