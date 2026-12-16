"""Module 4: Tourist Behavior, Repeat-Visit Decomposition & RFM-Style Segmentation."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from analytics.customer_segmentation import analyze_tourist_behavior
from components.charts import (
    render_bar_chart,
    render_chart_insight,
    render_data_table,
    render_donut_chart,
)
from components.kpi_cards import render_kpi_grid, render_page_header
from components.theme import CHART_SEQUENCE, style_plotly_figure
from utils.formatting import fmt_float, fmt_int, fmt_pct


def render(df: pd.DataFrame, filter_desc: str) -> None:
    render_page_header(
        "Tourist Behavior & Segmentation Analytics",
        f"Visit frequency, same- vs. multi-attraction repeat behavior, and RFM-style engagement tiers. Scope: {filter_desc}",
        badge="Customer Engagement & Retention",
        about=(
            "This page analyzes how tourists engage over time—separating single-visit travelers from repeat visitors, "
            "distinguishing same-site revisits from multi-attraction explorers, and clustering users into behavioral engagement segments."
        ),
    )

    if df.empty:
        st.warning("No behavioral records match the active filters.")
        return

    st.info(
        "Methodology Note: Segmentation uses RFM-style behavioral dimensions — **Recency** (months since last visit), "
        "**Frequency** (visit count), and **Satisfaction** (mean rating). Monetary Customer Lifetime Value (CLV) is not "
        "reported because the dataset contains no spend or ticket-price fields."
    )

    beh = analyze_tourist_behavior(df)
    rep = beh["repeat_breakdown"]
    seg_df = beh["segment_summary"]
    freq_df = beh["frequency_dist"]
    profiles = beh["user_profiles"]

    rep_rate = rep["repeat_users"] / max(rep["total_users"], 1) * 100.0
    avg_v = len(df) / max(rep["total_users"], 1)

    render_kpi_grid(
        [
            {"label": "Unique Tourists", "value": fmt_int(rep["total_users"]), "sub": f"{fmt_int(len(df))} total visits"},
            {"label": "Avg Visits / Tourist", "value": fmt_float(avg_v), "sub": f"Max: {int(profiles['visits'].max())} visits"},
            {"label": "Repeat Visitors (>=2)", "value": fmt_int(rep["repeat_users"]), "sub": fmt_pct(rep_rate), "tone": "info"},
            {"label": "Multi-Attraction Explorers", "value": fmt_int(rep["different_attraction_only_users"] + rep["both_repeat_users"]), "sub": f"Same-site only: {fmt_int(rep['same_attraction_only_users'])}", "tone": "ok"},
        ],
        cols_per_row=4,
    )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        render_bar_chart(
            freq_df,
            x="Visit Count Bucket",
            y="Tourists",
            title="Visit Frequency Distribution per Tourist",
            height=370,
            insight=f"Most travelers ({freq_df.iloc[0]['Share %']:.1f}%) appear once, while {fmt_pct(rep_rate)} return for 2 or more recorded visits.",
        )
    with c2:
        rep_dist = profiles["RepeatType"].value_counts().reset_index()
        rep_dist.columns = ["RepeatType", "Tourists"]
        render_donut_chart(
            rep_dist,
            names="RepeatType",
            values="Tourists",
            title="Single-Visit vs. Repeat Visit Typology",
            height=370,
            insight="Separates repeat tourists into multi-attraction explorers vs. same-attraction re-visitors to target cross-selling vs. loyalty rewards.",
        )

    c3, c4 = st.columns(2)
    with c3:
        render_bar_chart(
            seg_df,
            x="EngagementSegment",
            y="tourists",
            title="Behavioral Engagement Segments",
            horizontal=True,
            height=380,
            insight=f"'{seg_df.iloc[0]['EngagementSegment']}' is the largest segment ({seg_df.iloc[0]['tourist_share_pct']:.1f}%), showing where retention campaigns can scale.",
        )
    with c4:
        fig_sc = px.scatter(
            seg_df,
            x="avg_visits",
            y="avg_rating",
            size="tourists",
            color="EngagementSegment",
            hover_data=["avg_recency_months", "avg_unique_attractions"],
            color_discrete_sequence=CHART_SEQUENCE,
        )
        st.plotly_chart(style_plotly_figure(fig_sc, height=380, title="Segment Profile: Frequency vs. Avg Satisfaction"), width="stretch")
        render_chart_insight("Bubble size shows segment headcount; higher-frequency segments consistently sustain strong satisfaction while At-Risk users cluster below 2.5★.")

    cb = beh["continent_behavior"]
    render_bar_chart(
        cb,
        x="UserContinent",
        y="repeat_rate_pct",
        title="Repeat Visitor Rate (%) by Tourist Origin Continent",
        text_auto=".1f",
        height=350,
        insight=(
            f"Tourists from {cb.iloc[0]['UserContinent']} show the highest repeat-visit propensity ({cb.iloc[0]['repeat_rate_pct']:.1f}%), "
            "highlighting regional loyalty differences."
            if not cb.empty else None
        ),
    )

    render_data_table(seg_df, title="Engagement Segment Summary", download_filename="tourist_segments_summary.csv", key_prefix="seg_sum")
    render_data_table(
        profiles.sort_values("visits", ascending=False).head(500),
        title="Top Engaged Tourist Profiles (Sample Top 500)",
        download_filename="tourist_profiles_top500.csv",
        searchable=True,
        key_prefix="seg_prof",
    )
