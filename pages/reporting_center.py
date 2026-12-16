"""Module 12: Enterprise Reporting & Export Center."""

from __future__ import annotations

from typing import Dict

import pandas as pd
import streamlit as st

from analytics.attraction_analysis import analyze_attractions
from analytics.customer_segmentation import analyze_tourist_behavior
from analytics.eda import compute_executive_kpis, compute_time_trends
from analytics.insights_engine import generate_business_insights
from analytics.statistical_tests import compute_descriptive_statistics, run_hypothesis_tests
from analytics.tourism_analysis import analyze_demographics, analyze_visit_modes
from components.kpi_cards import render_page_header
from database.queries import append_audit_event, query_table
from models.classification import load_classification_bundle
from models.recommendation import load_recommendation_bundle
from models.regression import load_regression_bundle
from utils.export import build_excel_report, build_markdown_summary, build_pdf_report


REPORT_TYPES = [
    "Executive Tourism Report",
    "Destination Performance Report",
    "Attraction Performance Report",
    "Tourist Behavior Report",
    "Visit Mode Report",
    "Statistical Analysis Report",
    "Machine Learning Evaluation Report",
    "Recommendation System Report",
    "Data Quality Report",
]


def _assemble_report_payload(report_type: str, df: pd.DataFrame) -> tuple[list[str], Dict[str, pd.DataFrame], list[str]]:
    kpis = compute_executive_kpis(df)
    bullets = [
        f"Total Visits: {kpis['total_visits']:,} across {kpis['unique_tourists']:,} unique tourists.",
        f"Average Rating: {kpis['avg_rating']:.2f}/5.00 | Satisfaction Rate (4-5★): {kpis['satisfaction_rate_pct']:.2f}% | Repeat Rate: {kpis['repeat_visitor_rate_pct']:.2f}%.",
        f"Top Attraction: {kpis['most_popular_attraction']} | Top Category: {kpis['most_popular_category']} | Top Visit Mode: {kpis['most_common_visit_mode']}.",
    ]
    defs = [
        "Satisfaction Rate (%): Share of visits with Rating >= 4.",
        "Low-Rating Rate (%): Share of visits with Rating <= 2.",
        "Repeat Visitor Rate (%): Share of unique UserIds with >= 2 recorded visits.",
    ]
    tables: Dict[str, pd.DataFrame] = {}

    if report_type == "Executive Tourism Report":
        trends = compute_time_trends(df)
        attr = analyze_attractions(df)
        tables = {
            "KPI_Scorecard": pd.DataFrame(kpis.get("scorecard_comparisons", [])),
            "Yearly_Trends": trends["yearly"],
            "Top_Attractions": attr["top10"],
            "Actionable_Insights": pd.DataFrame(generate_business_insights(df)),
        }
    elif report_type == "Destination Performance Report":
        attr = analyze_attractions(df)
        demo = analyze_demographics(df)
        tables = {
            "Destination_Cities": attr["destinations"],
            "Origin_Continents": demo["by_continent"],
            "Top_Origin_Countries": demo["by_country"].head(30),
        }
    elif report_type == "Attraction Performance Report":
        attr = analyze_attractions(df)
        tables = {
            "All_Attractions": attr["attractions"],
            "Attraction_Categories": attr["categories"],
        }
    elif report_type == "Tourist Behavior Report":
        beh = analyze_tourist_behavior(df)
        tables = {
            "Segment_Summary": beh["segment_summary"],
            "Visit_Frequency": beh["frequency_dist"],
            "Continent_Behavior": beh["continent_behavior"],
        }
    elif report_type == "Visit Mode Report":
        vm = analyze_visit_modes(df)
        tables = {
            "Visit_Mode_Summary": vm["summary"],
            "Mode_by_Category": vm["by_category"],
            "Mode_by_Year": vm["by_year"],
        }
    elif report_type == "Statistical Analysis Report":
        tables = {
            "Descriptive_Statistics": compute_descriptive_statistics(df),
            "Hypothesis_Tests": run_hypothesis_tests(df),
        }
    elif report_type == "Machine Learning Evaluation Report":
        reg = load_regression_bundle()
        clf = load_classification_bundle()
        tables = {
            "Regression_Leaderboard": reg["leaderboard"] if reg else pd.DataFrame(),
            "Classification_Leaderboard": clf["leaderboard"] if clf else pd.DataFrame(),
        }
        bullets = [
            reg["validation_note"] if reg else "Regression bundle not yet trained.",
            clf["validation_note"] if clf else "Classification bundle not yet trained.",
        ]
    elif report_type == "Recommendation System Report":
        rec = load_recommendation_bundle()
        tables = {
            "Offline_Evaluation": rec["evaluation"] if rec else pd.DataFrame(),
            "Attraction_Catalog_Stats": rec["items_df"] if rec else pd.DataFrame(),
        }
    elif report_type == "Data Quality Report":
        tables = {
            "Quality_Scorecard": query_table("data_quality_scorecard"),
            "Cleaning_History": query_table("data_cleaning_log"),
            "Anomaly_Audit": query_table("data_anomaly_audit"),
            "Referential_Integrity": query_table("referential_integrity_audit"),
        }

    return bullets, tables, defs


def render(df: pd.DataFrame, filter_desc: str) -> None:
    render_page_header(
        "Enterprise Reporting Center",
        "Generate stakeholder-ready PDF, multi-sheet Excel, CSV, and printable Markdown reports stamped with period, filters, and data governance notes.",
        badge="Exports & Executive Documentation",
        about=(
            "This reporting hub compiles filtered tourism analytics, statistical tests, ML leaderboards, and data quality audits "
            "into formatted Excel workbooks, stakeholder PDFs, printable Markdown briefs, and raw CSV downloads."
        ),
    )

    period_label = (
        f"{int(df['VisitYear'].min())}-{int(df['VisitYear'].max())}"
        if not df.empty
        else "Empty Filter Scope"
    )

    sel_report = st.selectbox("Select Report Template", REPORT_TYPES, key="rep_template")
    bullets, tables, defs = _assemble_report_payload(sel_report, df)

    st.markdown("<div class='t360-section-title'>Report Preview</div>", unsafe_allow_html=True)
    for b in bullets:
        st.markdown(f"- {b}")

    for name, tbl in tables.items():
        with st.expander(f"Preview Sheet / Section: {name} ({len(tbl):,} rows)", expanded=False):
            st.dataframe(tbl.head(50), width="stretch", hide_index=True)

    slug = sel_report.lower().replace(" ", "_")

    col1, col2, col3 = st.columns(3)
    with col1:
        excel_bytes = build_excel_report(tables, sel_report, filter_desc, period_label)
        if st.download_button(
            "Download Multi-Sheet Excel (.xlsx)",
            data=excel_bytes,
            file_name=f"tourism360_{slug}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        ):
            append_audit_event("EXPORT_EXCEL", f"Exported {sel_report} ({filter_desc})")

    with col2:
        pdf_bytes = build_pdf_report(sel_report, period_label, filter_desc, bullets, tables, defs)
        if st.download_button(
            "Download Stakeholder PDF (.pdf)",
            data=pdf_bytes,
            file_name=f"tourism360_{slug}.pdf",
            mime="application/pdf",
            width="stretch",
        ):
            append_audit_event("EXPORT_PDF", f"Exported {sel_report} ({filter_desc})")

    with col3:
        if not df.empty:
            kpis = compute_executive_kpis(df)
            insights = generate_business_insights(df)
            md_str = build_markdown_summary(sel_report, period_label, filter_desc, kpis, insights)
            st.download_button(
                "Download Printable Brief (.md)",
                data=md_str.encode("utf-8"),
                file_name=f"tourism360_{slug}.md",
                mime="text/markdown",
                width="stretch",
            )

    st.divider()
    st.markdown("<div class='t360-section-title'>Filtered Analytical Dataset Export (CSV)</div>", unsafe_allow_html=True)
    if not df.empty:
        st.download_button(
            f"Download Filtered Analytical Dataset ({len(df):,} rows CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="tourism360_filtered_visits.csv",
            mime="text/csv",
        )
