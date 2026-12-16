"""Module 1: Executive Tourism Overview & Management Scorecards."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from analytics.attraction_analysis import analyze_attractions
from analytics.eda import compute_executive_kpis, compute_rating_distribution, compute_time_trends
from analytics.insights_engine import generate_business_insights
from analytics.tourism_analysis import analyze_demographics, analyze_visit_modes
from components.charts import (
    render_bar_chart,
    render_chart_insight,
    render_choropleth_country_map,
    render_data_table,
    render_donut_chart,
    render_line_chart,
)
from components.kpi_cards import render_kpi_grid, render_page_header
from components.theme import OCEAN_GRADIENT, style_plotly_figure
from config.settings import DEFAULT_KPI_TARGETS
from utils.formatting import fmt_float, fmt_int, fmt_pct


def render(df: pd.DataFrame, filter_desc: str) -> None:
    render_page_header(
        "Executive Tourism Overview",
        f"Unified management intelligence across tourist volume, satisfaction, origins, and attraction performance. Scope: {filter_desc}",
        badge="Tourism360 • Executive BI",
        about=(
            "This executive command center gives tourism executives and destination managers an instant health check of visitor demand, "
            "satisfaction ratings against configurable targets, top source markets, seasonal patterns, and priority strategic actions."
        ),
    )

    if df.empty:
        st.warning("No records match the active global filters. Reset filters in the sidebar to view executive analytics.")
        return

    with st.expander("Configure Executive KPI Targets (Benchmarked Against Actuals)", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        t_rating = c1.number_input("Target Avg Rating", 1.0, 5.0, float(DEFAULT_KPI_TARGETS["target_avg_rating"]), 0.05)
        t_sat = c2.number_input("Target Satisfaction % (4-5★)", 10.0, 100.0, float(DEFAULT_KPI_TARGETS["target_satisfaction_rate_pct"]), 1.0)
        t_rep = c3.number_input("Target Repeat Rate %", 1.0, 100.0, float(DEFAULT_KPI_TARGETS["target_repeat_visitor_rate_pct"]), 1.0)
        t_low = c4.number_input("Max Low-Rating % (1-2★)", 0.5, 50.0, float(DEFAULT_KPI_TARGETS["max_low_rating_rate_pct"]), 0.5)
        st.caption("Note: Operational targets are user-configurable reference thresholds, distinct from historical dataset actuals.")

    targets = {
        "target_avg_rating": t_rating,
        "target_satisfaction_rate_pct": t_sat,
        "target_repeat_visitor_rate_pct": t_rep,
        "max_low_rating_rate_pct": t_low,
    }
    kpis = compute_executive_kpis(df, targets=targets)

    yoy_sub = (
        f"YoY ({kpis['prev_year']}→{kpis['latest_year']}): {fmt_pct(kpis['yoy_visits_pct'], 1, signed=True)}"
        if kpis["yoy_visits_pct"] is not None
        else "Single-year scope"
    )
    mom_sub = (
        f"MoM ({kpis['prev_ym']}→{kpis['latest_ym']}): {fmt_pct(kpis['mom_visits_pct'], 1, signed=True)}"
        if kpis["mom_visits_pct"] is not None
        else "Single-month scope"
    )

    cards = [
        {"label": "Total Visits", "value": fmt_int(kpis["total_visits"]), "sub": yoy_sub, "tone": "info"},
        {"label": "Unique Tourists", "value": fmt_int(kpis["unique_tourists"]), "sub": f"{fmt_float(kpis['avg_visits_per_tourist'])} visits / tourist", "tone": "info"},
        {"label": "Average Rating", "value": f"{fmt_float(kpis['avg_rating'])} / 5.0", "sub": f"Target {t_rating:.2f}", "tone": "ok" if kpis["avg_rating"] >= t_rating else "warn"},
        {"label": "Satisfaction Rate (4-5★)", "value": fmt_pct(kpis["satisfaction_rate_pct"]), "sub": f"Low (1-2★): {fmt_pct(kpis['low_rating_rate_pct'])}", "tone": "ok" if kpis["satisfaction_rate_pct"] >= t_sat else "warn"},
        {"label": "Repeat Visitor Rate", "value": fmt_pct(kpis["repeat_visitor_rate_pct"]), "sub": mom_sub, "tone": "ok" if kpis["repeat_visitor_rate_pct"] >= t_rep else "info"},
        {"label": "Attractions & Categories", "value": f"{kpis['total_attractions']} / {kpis['total_categories']}", "sub": f"{kpis['countries_represented']} countries • {kpis['cities_represented']:,} cities"},
        {"label": "Most Popular Attraction", "value": kpis["most_popular_attraction"][:26], "sub": f"Top Category: {kpis['most_popular_category']}"},
        {"label": "Top Visit Mode", "value": kpis["most_common_visit_mode"], "sub": "Dominant travel party segment", "tone": "info"},
    ]
    render_kpi_grid(cards, cols_per_row=4)

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    trends = compute_time_trends(df)
    demo = analyze_demographics(df)
    attr_res = analyze_attractions(df)
    vm_res = analyze_visit_modes(df)
    rat_dist = compute_rating_distribution(df)

    # Dynamic chart narrative strings
    yr_df = trends["yearly"]
    if not yr_df.empty:
        peak_yr = yr_df.sort_values("visits", ascending=False).iloc[0]
        low_yr = yr_df.sort_values("visits", ascending=True).iloc[0]
        yr_insight = (
            f"Visitor volume peaked in {int(peak_yr['VisitYear'])} ({int(peak_yr['visits']):,} visits) and fell to a trough in "
            f"{int(low_yr['VisitYear'])} ({int(low_yr['visits']):,} visits), illustrating strong pre-pandemic expansion followed by the 2020–2022 travel contraction."
        )
    else:
        yr_insight = None

    mo_df = trends["monthly_seasonality"]
    if not mo_df.empty:
        pk_m = mo_df.sort_values("visits", ascending=False).iloc[0]
        lw_m = mo_df.sort_values("visits", ascending=True).iloc[0]
        mo_insight = (
            f"Tourism demand is seasonally strongest in {pk_m['MonthName']} ({int(pk_m['visits']):,} visits) and quietest in "
            f"{lw_m['MonthName']} ({int(lw_m['visits']):,} visits), guiding peak staffing and shoulder-season promotions."
        )
    else:
        mo_insight = None

    cont_df = demo["by_continent"]
    cont_insight = (
        f"{cont_df.iloc[0]['UserContinent']} is the #1 origin continent ({cont_df.iloc[0]['visit_share_pct']:.1f}% of visits, "
        f"avg {cont_df.iloc[0]['avg_rating']:.2f}★), showing heavy reliance on regional and core long-haul feeder markets."
        if not cont_df.empty else None
    )

    vm_sum = vm_res["summary"]
    vm_insight = (
        f"{vm_sum.iloc[0]['VisitModeName']} travelers represent the largest share ({vm_sum.iloc[0]['share_pct']:.1f}%), followed by "
        f"{vm_sum.iloc[1]['VisitModeName']} ({vm_sum.iloc[1]['share_pct']:.1f}%), shaping package and amenity priorities."
        if len(vm_sum) >= 2 else None
    )

    top10_df = attr_res["top10"]
    top_attr_insight = (
        f"'{top10_df.iloc[0]['Attraction']}' ({top10_df.iloc[0]['DestinationCity']}) leads total footfall with "
        f"{int(top10_df.iloc[0]['visits']):,} visits ({top10_df.iloc[0]['visit_share_pct']:.1f}% share), demonstrating strong anchor concentration."
        if not top10_df.empty else None
    )

    cat_sorted = attr_res["categories"].sort_values("avg_rating", ascending=False)
    cat_insight = (
        f"'{cat_sorted.iloc[0]['AttractionType']}' achieves the highest satisfaction ({cat_sorted.iloc[0]['avg_rating']:.2f}★), "
        f"while '{cat_sorted.iloc[-1]['AttractionType']}' trails at {cat_sorted.iloc[-1]['avg_rating']:.2f}★."
        if not cat_sorted.empty else None
    )

    pos_share = float(rat_dist.loc[rat_dist["Rating"] >= 4, "Share %"].sum()) if not rat_dist.empty else 0.0
    rat_insight = (
        f"Sentiment is strongly positive with {pos_share:.1f}% of all visits rated 4★ or 5★, while 1–2★ ratings account for "
        f"{float(rat_dist.loc[rat_dist['Rating'] <= 2, 'Share %'].sum()):.1f}% and flag improvement opportunities."
        if not rat_dist.empty else None
    )

    ctry_df = demo["by_country"]
    map_insight = (
        f"Tourists span {kpis['countries_represented']} countries, led by {ctry_df.iloc[0]['UserCountry']} "
        f"({int(ctry_df.iloc[0]['visits']):,} visits); darker/brighter shading highlights higher inbound concentration."
        if not ctry_df.empty else None
    )

    scorecard_df = pd.DataFrame(kpis["scorecard_comparisons"])
    render_data_table(scorecard_df, title="Executive KPI Scorecard (Actual vs Configurable Target)", key_prefix="exec_sc")

    c_left, c_right = st.columns(2)
    with c_left:
        render_line_chart(trends["yearly"], x="VisitYear", y="visits", title="Annual Tourism Visit Volume (YoY Trend)", insight=yr_insight)
    with c_right:
        render_line_chart(trends["monthly_seasonality"], x="MonthName", y="visits", title="Monthly Tourism Seasonality Profile", insight=mo_insight)

    c1, c2 = st.columns(2)
    with c1:
        render_donut_chart(cont_df, names="UserContinent", values="visits", title="Tourist Origin Share by Continent", insight=cont_insight)
    with c2:
        render_donut_chart(vm_sum, names="VisitModeName", values="visits", title="Visit Mode Distribution", insight=vm_insight)

    c3, c4 = st.columns(2)
    with c3:
        render_bar_chart(
            top10_df,
            x="Attraction",
            y="visits",
            color="DestinationCity",
            title="Top 10 Most Visited Attractions",
            horizontal=True,
            height=400,
            insight=top_attr_insight,
        )
    with c4:
        render_bar_chart(
            cat_sorted,
            x="AttractionType",
            y="avg_rating",
            title="Average Rating by Attraction Category",
            horizontal=True,
            height=400,
            text_auto=".2f",
            insight=cat_insight,
        )

    c5, c6 = st.columns(2)
    with c5:
        fig_r = px.bar(
            rat_dist,
            x="Rating",
            y="Visits",
            color="Rating",
            text="Share %",
            color_continuous_scale=OCEAN_GRADIENT,
        )
        fig_r.update_coloraxes(showscale=False)
        fig_r.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(style_plotly_figure(fig_r, height=370, title="Rating Distribution (1-5 Scale)"), width="stretch")
        render_chart_insight(rat_insight)
    with c6:
        render_choropleth_country_map(
            ctry_df,
            country_col="UserCountry",
            value_col="visits",
            title="Global Tourist Origin Footprint",
            hover_cols=["UserContinent", "visits", "avg_rating"],
            height=370,
            insight=map_insight,
        )

    insights = generate_business_insights(df)
    if insights:
        st.markdown("<div class='t360-section-title'>Management Summary & Evidence-Based Takeaways</div>", unsafe_allow_html=True)
        for item in insights[:4]:
            st.markdown(
                f"""
                <div class="t360-card">
                    <b>{item['Title']}</b> <span class="t360-badge t360-badge-info">{item['Category']}</span><br/>
                    <span style="font-size:0.9rem;">{item['Observation']} <b>({item['Supporting Metric']})</b></span><br/>
                    <span style="font-size:0.85rem; opacity:0.85;"><i>Recommended Action:</i> {item['Recommended Action']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
