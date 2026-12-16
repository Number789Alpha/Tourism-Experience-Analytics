"""Module 7: Statistical Analysis & Hypothesis Testing Engine."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from analytics.statistical_tests import compute_descriptive_statistics, run_hypothesis_tests
from components.charts import render_chart_insight, render_data_table, render_heatmap_matrix
from components.kpi_cards import render_page_header
from components.theme import CHART_SEQUENCE, HEATMAP_VIBRANT, style_plotly_figure


def render(df: pd.DataFrame, filter_desc: str) -> None:
    render_page_header(
        "Statistical Analysis",
        f"Descriptive statistics, distribution diagnostics, cross-tabulations, and assumption-aware hypothesis testing. Scope: {filter_desc}",
        badge="Rigorous Quantitative Inference",
        about=(
            "This page validates observed tourism patterns with formal statistical rigor—summarizing central tendency and spread, "
            "exploring multi-dimensional contingency matrices, and running parametric/non-parametric hypothesis tests with effect sizes."
        ),
    )

    if df.empty:
        st.warning("No records match the active filters.")
        return

    alpha = st.radio("Significance Level (α)", [0.01, 0.05, 0.10], index=1, horizontal=True)

    desc_df = compute_descriptive_statistics(df)
    render_data_table(desc_df, title="Descriptive Statistics Summary", download_filename="descriptive_statistics.csv", key_prefix="stat_desc")

    c1, c2 = st.columns(2)
    with c1:
        user_counts = df.groupby("UserId", as_index=False)["TransactionId"].count().rename(columns={"TransactionId": "Visits"})
        fig_u = px.histogram(user_counts, x="Visits", nbins=25, color_discrete_sequence=[CHART_SEQUENCE[0]])
        fig_u.update_traces(marker_line_width=0.5, marker_line_color="rgba(255,255,255,0.2)")
        st.plotly_chart(style_plotly_figure(fig_u, height=340, title="Distribution of Visits per Tourist"), width="stretch")
        render_chart_insight(
            f"Shows strong right-skew in tourist engagement: median visits per user is {user_counts['Visits'].median():.0f} "
            f"(mean {user_counts['Visits'].mean():.2f}), with a small tail of frequent visitors up to {int(user_counts['Visits'].max())} visits."
        )
    with c2:
        fig_box = px.box(df, x="VisitModeName", y="Rating", color="VisitModeName", color_discrete_sequence=CHART_SEQUENCE)
        st.plotly_chart(style_plotly_figure(fig_box, height=340, title="Rating Spread Across Visit Modes"), width="stretch")
        render_chart_insight(
            "Boxplots compare median and interquartile rating ranges (1–5★) across travel modes, highlighting outliers and sentiment consistency."
        )

    st.markdown("<div class='t360-section-title'>Interactive Contingency & Cross-Tabulation Explorer</div>", unsafe_allow_html=True)
    x1, x2, x3 = st.columns(3)
    dim_opts = ["VisitModeName", "UserContinent", "AttractionType", "DestinationCity", "Season"]
    row_dim = x1.selectbox("Row Dimension", dim_opts, index=2, key="stat_row")
    col_dim = x2.selectbox("Column Dimension", dim_opts, index=0, key="stat_col")
    norm_opt = x3.selectbox("Display Values", ["Counts", "Row %", "Column %", "Mean Rating"], key="stat_norm")

    if row_dim == col_dim:
        st.info("Select two distinct dimensions for cross-tabulation.")
    else:
        if norm_opt == "Mean Rating":
            ct = df.pivot_table(index=row_dim, columns=col_dim, values="Rating", aggfunc="mean").round(2)
            fmt = ".2f"
        elif norm_opt == "Row %":
            ct = (pd.crosstab(df[row_dim], df[col_dim], normalize="index") * 100.0).round(1)
            fmt = ".1f"
        elif norm_opt == "Column %":
            ct = (pd.crosstab(df[row_dim], df[col_dim], normalize="columns") * 100.0).round(1)
            fmt = ".1f"
        else:
            ct = pd.crosstab(df[row_dim], df[col_dim])
            fmt = ".0f"
        render_heatmap_matrix(
            ct,
            title=f"{row_dim} × {col_dim} ({norm_opt})",
            color_scale=HEATMAP_VIBRANT,
            height=420,
            text_auto=fmt,
            insight=f"Displays {norm_opt.lower()} across {row_dim} and {col_dim}; brighter cells signal stronger concentration or higher average satisfaction.",
        )

    tests_df = run_hypothesis_tests(df, alpha=alpha)
    render_data_table(tests_df, title="Statistical Hypothesis Testing Results", download_filename="hypothesis_tests.csv", key_prefix="stat_tests")
