"""Module 3: Attraction Analytics & Popularity-Satisfaction Quadrants."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from analytics.attraction_analysis import analyze_attractions
from components.charts import (
    render_bar_chart,
    render_chart_insight,
    render_data_table,
    render_heatmap_matrix,
)
from components.kpi_cards import render_kpi_grid, render_page_header
from components.theme import CHART_SEQUENCE, HEATMAP_VIBRANT, style_plotly_figure
from utils.formatting import fmt_int


def render(df: pd.DataFrame, filter_desc: str) -> None:
    render_page_header(
        "Attraction Analytics",
        f"Popularity vs. satisfaction benchmarking across attractions, categories, and Indonesian destination hubs. Scope: {filter_desc}",
        badge="Destination & Product Performance",
        about=(
            "This page evaluates individual attractions, attraction categories, and destination cities (Bali, Malang, Yogyakarta) "
            "by separating raw footfall popularity from visitor rating satisfaction—surfacing Flagship Stars, Hidden Gems, and Improvement Priorities."
        ),
    )

    if df.empty:
        st.warning("No attraction visits match the active filters.")
        return

    res = analyze_attractions(df)
    attr_df = res["attractions"]
    cat_df = res["categories"]
    dest_df = res["destinations"]

    most_vis = attr_df.sort_values("visits", ascending=False).iloc[0]
    least_vis = attr_df.sort_values("visits", ascending=True).iloc[0]
    high_rat = attr_df.sort_values(["avg_rating", "visits"], ascending=[False, False]).iloc[0]

    render_kpi_grid(
        [
            {"label": "Transacted Attractions", "value": fmt_int(len(attr_df)), "sub": f"{len(cat_df)} categories across {len(dest_df)} destinations"},
            {"label": "Most Visited Attraction", "value": most_vis["Attraction"][:24], "sub": f"{int(most_vis['visits']):,} visits ({most_vis['avg_rating']:.2f}★)", "tone": "info"},
            {"label": "Highest Rated Attraction", "value": high_rat["Attraction"][:24], "sub": f"{high_rat['avg_rating']:.2f}★ ({int(high_rat['visits']):,} visits)", "tone": "ok"},
            {"label": "Least Visited Attraction", "value": least_vis["Attraction"][:24], "sub": f"{int(least_vis['visits']):,} visits ({least_vis['avg_rating']:.2f}★)", "tone": "warn"},
        ],
        cols_per_row=4,
    )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    med_v = float(attr_df["visits"].median())
    med_r = float(attr_df["avg_rating"].median())
    fig_q = px.scatter(
        attr_df,
        x="visits",
        y="avg_rating",
        size="unique_tourists",
        color="Quadrant",
        hover_name="Attraction",
        hover_data=["AttractionType", "DestinationCity", "satisfaction_pct", "low_rating_pct"],
        color_discrete_sequence=CHART_SEQUENCE,
    )
    fig_q.add_vline(x=med_v, line_dash="dash", line_color="rgba(148,163,184,0.6)", annotation_text="Median Visits")
    fig_q.add_hline(y=med_r, line_dash="dash", line_color="rgba(148,163,184,0.6)", annotation_text="Median Rating")
    st.plotly_chart(
        style_plotly_figure(fig_q, height=430, title="Attraction Popularity vs. Satisfaction Quadrant Matrix"),
        width="stretch",
    )
    render_chart_insight(
        f"Quadrants split attractions at median volume ({med_v:,.0f} visits) and median rating ({med_r:.2f}★): "
        "top-right Flagship Stars lead both metrics, top-left Hidden Gems deserve promotion, and bottom-right high-traffic sites need experience upgrades."
    )

    c1, c2 = st.columns(2)
    with c1:
        render_bar_chart(
            res["top10"],
            x="Attraction",
            y="visits",
            color="DestinationCity",
            title="Top 10 Attractions by Visit Frequency",
            horizontal=True,
            height=390,
            insight=f"Top 10 attractions led by '{most_vis['Attraction']}' ({int(most_vis['visits']):,} visits); bars are colored by destination city.",
        )
    with c2:
        render_bar_chart(
            res["bottom10"],
            x="Attraction",
            y="visits",
            color="DestinationCity",
            title="Bottom 10 Attractions by Visit Frequency",
            horizontal=True,
            height=390,
            insight=f"Lowest-traffic attractions starting with '{least_vis['Attraction']}' ({int(least_vis['visits']):,} visits), identifying under-discovered inventory.",
        )

    c3, c4 = st.columns(2)
    with c3:
        render_bar_chart(
            cat_df,
            x="AttractionType",
            y="visits",
            title="Attraction Category Visit Share",
            horizontal=True,
            height=400,
            insight=f"'{cat_df.iloc[0]['AttractionType']}' captures the largest category demand ({cat_df.iloc[0]['visit_share_pct']:.1f}% of visits).",
        )
    with c4:
        render_bar_chart(
            dest_df,
            x="DestinationCity",
            y="visits",
            color="DestinationProvince",
            title="Destination City Visit Volume (Bali, Malang, Yogyakarta)",
            height=400,
            insight=f"{dest_df.iloc[0]['DestinationCity']} dominates destination share ({dest_df.iloc[0]['visit_share_pct']:.1f}%), while Malang and Yogyakarta offer secondary circuit growth.",
        )

    cd_piv = df.pivot_table(index="AttractionType", columns="DestinationCity", values="Rating", aggfunc="mean")
    render_heatmap_matrix(
        cd_piv,
        title="Average Rating: Attraction Category × Destination City",
        color_scale=HEATMAP_VIBRANT,
        height=420,
        text_auto=".2f",
        insight="Compares mean ratings where categories appear in each Indonesian hub, revealing which destination excels per attraction type.",
    )

    st.markdown("<div class='t360-section-title'>Attraction Drill-Through Inspector</div>", unsafe_allow_html=True)
    sel_attr = st.selectbox("Select an Attraction for Trend & Visitor Breakdown", attr_df["Attraction"].tolist(), key="attr_drill_sel")
    sub = df[df["Attraction"] == sel_attr]
    dc1, dc2 = st.columns(2)
    with dc1:
        yr_tr = sub.groupby("VisitYear", as_index=False).agg(visits=("TransactionId", "count"), avg_rating=("Rating", "mean"))
        fig_t = px.line(yr_tr, x="VisitYear", y="avg_rating", markers=True, line_shape="spline", color_discrete_sequence=CHART_SEQUENCE)
        fig_t.update_traces(line=dict(width=3, color=CHART_SEQUENCE[2]), marker=dict(size=7, color=CHART_SEQUENCE[3]))
        st.plotly_chart(style_plotly_figure(fig_t, height=320, title=f"Yearly Rating Trend — {sel_attr}"), width="stretch")
        render_chart_insight(f"Tracks year-by-year satisfaction stability for '{sel_attr}' (mean {sub['Rating'].mean():.2f}★ across {len(sub):,} visits).")
    with dc2:
        vm_tr = sub.groupby("VisitModeName", as_index=False).agg(visits=("TransactionId", "count"), avg_rating=("Rating", "mean"))
        render_bar_chart(
            vm_tr,
            x="VisitModeName",
            y="visits",
            title=f"Visitor Modes — {sel_attr}",
            height=320,
            insight=f"Shows which travel party types most frequently visit '{sel_attr}', informing targeted packaging.",
        )

    render_data_table(attr_df, title="Full Attraction Performance Scorecard", download_filename="attraction_scorecard.csv", searchable=True, key_prefix="attr_tbl")
