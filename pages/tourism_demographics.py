"""Module 2: Tourism Demographics Analytics (Tourist Origin Geography)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from analytics.tourism_analysis import analyze_demographics, analyze_visit_modes
from components.charts import (
    render_bar_chart,
    render_chart_insight,
    render_choropleth_country_map,
    render_data_table,
    render_donut_chart,
    render_heatmap_matrix,
)
from components.kpi_cards import render_kpi_grid, render_page_header
from components.theme import CHART_SEQUENCE, HEATMAP_VIBRANT, style_plotly_figure
from utils.formatting import fmt_float, fmt_int


def render(df: pd.DataFrame, filter_desc: str) -> None:
    render_page_header(
        "Tourism Demographics Analytics",
        f"Geographical origin intelligence across Continents, Regions, Countries, and verified Cities. Scope: {filter_desc}",
        badge="Origin Geography • Strictly Separated from Destination City",
        about=(
            "This page maps where tourists travel from (origin continent, region, country, and verified city) and how origin "
            "markets differ in travel mode and attraction category preferences—helping marketing teams localize outreach."
        ),
    )

    if df.empty:
        st.warning("No demographic records match the active filters.")
        return

    st.info(
        "Data Integrity Note: Tourist origin geography uses `User.CountryId`, `User.RegionId`, and `User.ContinentId` "
        "(kept strictly separate from destination cities Bali, Malang, and Yogyakarta). 6,044 city-country mismatches in raw "
        "`City.xlsx` are flagged without distorting country totals."
    )

    demo = analyze_demographics(df)
    vm = analyze_visit_modes(df)
    cont_df = demo["by_continent"]
    reg_df = demo["by_region"]
    ctry_df = demo["by_country"]
    city_df = demo["by_city"]

    top_cont = cont_df.iloc[0]["UserContinent"] if not cont_df.empty else "N/A"
    top_ctry = ctry_df.iloc[0]["UserCountry"] if not ctry_df.empty else "N/A"
    top_reg = reg_df.iloc[0]["UserRegion"] if not reg_df.empty else "N/A"

    render_kpi_grid(
        [
            {"label": "Origin Continents", "value": fmt_int(len(cont_df)), "sub": f"Leader: {top_cont}", "tone": "info"},
            {"label": "Origin Regions", "value": fmt_int(len(reg_df)), "sub": f"Leader: {top_reg}"},
            {"label": "Origin Countries", "value": fmt_int(len(ctry_df)), "sub": f"Leader: {top_ctry}", "tone": "ok"},
            {"label": "Verified Origin Cities", "value": fmt_int(len(city_df)), "sub": f"Overall Avg Rating: {fmt_float(df['Rating'].mean())}★"},
        ],
        cols_per_row=4,
    )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    render_choropleth_country_map(
        ctry_df,
        country_col="UserCountry",
        value_col="visits",
        title="Global Tourist Origin Distribution (Visits by Country)",
        hover_cols=["UserContinent", "UserRegion", "visits", "unique_tourists", "avg_rating"],
        height=440,
        insight=(
            f"Shows inbound visitor concentration by home country across {len(ctry_df)} origins; "
            f"{top_ctry} ranks #1 with {int(ctry_df.iloc[0]['visits']):,} visits."
            if not ctry_df.empty else None
        ),
    )

    c1, c2 = st.columns(2)
    with c1:
        render_donut_chart(
            cont_df,
            names="UserContinent",
            values="visits",
            title="Visits by Origin Continent",
            insight=(
                f"{top_cont} contributes {cont_df.iloc[0]['visit_share_pct']:.1f}% of total visits, making it the primary regional volume anchor."
                if not cont_df.empty else None
            ),
        )
    with c2:
        render_bar_chart(
            ctry_df.head(15),
            x="UserCountry",
            y="visits",
            color="UserContinent",
            title="Top 15 Tourist Origin Countries",
            horizontal=True,
            insight=(
                f"Compares the top 15 source nations colored by continent; {top_ctry} leads ahead of "
                f"{ctry_df.iloc[1]['UserCountry']} ({int(ctry_df.iloc[1]['visits']):,} visits)."
                if len(ctry_df) >= 2 else None
            ),
        )

    c3, c4 = st.columns(2)
    with c3:
        render_bar_chart(
            reg_df.head(15),
            x="UserRegion",
            y="visits",
            color="UserContinent",
            title="Top 15 Origin Regions by Visit Volume",
            horizontal=True,
            insight=(
                f"{top_reg} leads all sub-regions with {int(reg_df.iloc[0]['visits']):,} visits "
                f"({reg_df.iloc[0]['visit_share_pct']:.1f}% share), pinpointing high-yield sub-continental clusters."
                if not reg_df.empty else None
            ),
        )
    with c4:
        fig_vm = px.bar(
            vm["by_continent"],
            x="UserContinent",
            y="visits",
            color="VisitModeName",
            barmode="stack",
            color_discrete_sequence=CHART_SEQUENCE,
        )
        st.plotly_chart(style_plotly_figure(fig_vm, height=380, title="Visit Mode Mix Across Origin Continents"), width="stretch")
        render_chart_insight(
            "Stacked bars reveal how travel party composition (Couples, Family, Friends, Solo, Business) shifts across origin continents."
        )

    cc = demo["country_category"]
    if not cc.empty:
        piv = cc.pivot_table(index="UserCountry", columns="AttractionType", values="visits", fill_value=0)
        render_heatmap_matrix(
            piv,
            title="Top 15 Countries × Attraction Category Visit Matrix",
            color_scale=HEATMAP_VIBRANT,
            height=440,
            text_auto=".0f",
            insight="Highlights which attraction categories attract the highest visit volume from each top origin country—brighter cells indicate strong market-product fit.",
        )

    st.markdown("<div class='t360-section-title'>Interactive Geographic Drill-Down (Continent → Region → Country)</div>", unsafe_allow_html=True)
    d1, d2, d3 = st.columns(3)
    sel_cont = d1.selectbox("Drill Continent", ["All"] + cont_df["UserContinent"].tolist(), key="demo_drill_cont")
    sub_df = df if sel_cont == "All" else df[df["UserContinent"] == sel_cont]
    sel_reg = d2.selectbox("Drill Region", ["All"] + sorted(sub_df["UserRegion"].unique().tolist()), key="demo_drill_reg")
    if sel_reg != "All":
        sub_df = sub_df[sub_df["UserRegion"] == sel_reg]
    sel_ctry = d3.selectbox("Drill Country", ["All"] + sorted(sub_df["UserCountry"].unique().tolist()), key="demo_drill_ctry")
    if sel_ctry != "All":
        sub_df = sub_df[sub_df["UserCountry"] == sel_ctry]

    drill_summary = (
        sub_df.groupby(["UserCountry", "DestinationCity", "AttractionType"], as_index=False)
        .agg(visits=("TransactionId", "count"), unique_tourists=("UserId", "nunique"), avg_rating=("Rating", "mean"))
        .sort_values("visits", ascending=False)
    )
    drill_summary["avg_rating"] = drill_summary["avg_rating"].round(3)
    render_data_table(drill_summary, download_filename="demographics_drilldown.csv", searchable=True, key_prefix="demo_drill")
