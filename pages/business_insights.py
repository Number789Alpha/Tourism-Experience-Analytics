"""Module 8: Tourism Business Intelligence & Actionable Insights Engine."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics.insights_engine import generate_business_insights
from components.charts import render_data_table
from components.kpi_cards import render_page_header


def render(df: pd.DataFrame, filter_desc: str) -> None:
    render_page_header(
        "Tourism Business Intelligence & Actionable Insights",
        f"Consultant-grade analytical findings translated into strategic tourism actions. Scope: {filter_desc}",
        badge="Decision Support Engine",
        about=(
            "This decision-support page synthesizes observed tourism metrics into structured consulting briefs—linking every finding "
            "to supporting metrics, benchmark comparisons, business interpretation, and concrete recommended actions."
        ),
    )

    if df.empty:
        st.warning("No records match the active filters.")
        return

    insights = generate_business_insights(df)
    if not insights:
        st.info("Insufficient data in current slice to synthesize insights.")
        return

    ins_df = pd.DataFrame(insights)
    cats = ["All"] + sorted(ins_df["Category"].unique().tolist())
    sel_cat = st.selectbox("Filter Insights by Domain", cats, key="ins_cat_filter")
    view_ins = insights if sel_cat == "All" else [i for i in insights if i["Category"] == sel_cat]

    for item in view_ins:
        st.markdown(
            f"""
            <div class="t360-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.4rem;">
                    <b style="font-size:1.02rem;">{item['Title']}</b>
                    <span class="t360-badge t360-badge-info">{item['Category']}</span>
                </div>
                <p style="margin:0.2rem 0;"><b>1. Observation:</b> {item['Observation']}</p>
                <p style="margin:0.2rem 0;"><b>2. Supporting Metric:</b> {item['Supporting Metric']}</p>
                <p style="margin:0.2rem 0;"><b>3. Relevant Comparison:</b> {item['Comparison']}</p>
                <p style="margin:0.2rem 0;"><b>4. Business Interpretation:</b> {item['Business Interpretation']}</p>
                <p style="margin:0.2rem 0;"><b>5. Recommended Action:</b> <span class="t360-badge t360-badge-ok">{item['Recommended Action']}</span></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_data_table(ins_df, title="Structured Insights Table", download_filename="business_insights.csv", key_prefix="ins_tbl")
