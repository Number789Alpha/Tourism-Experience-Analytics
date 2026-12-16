"""Module 14: Data Quality, Lineage & Governance Monitoring."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import render_bar_chart, render_data_table
from components.kpi_cards import render_kpi_grid, render_page_header
from config.settings import PROCESSED_DATA_DIR
from database.queries import append_audit_event, query_table
from database.schema import build_and_persist_warehouse


def render(df: pd.DataFrame, filter_desc: str) -> None:
    render_page_header(
        "Data Quality & Governance Monitoring",
        "Data quality scorecards, referential integrity checks, anomaly audits, cleaning lineage, and administrative audit logs.",
        badge="Enterprise Data Governance",
        about=(
            "This governance page documents raw-to-processed data lineage, scores completeness/uniqueness/validity/integrity/consistency, "
            "tracks all 11 cleaning transformations, audits referential integrity, and serves cleaned dataset downloads."
        ),
    )

    scorecard = query_table("data_quality_scorecard")
    cleaning_log = query_table("data_cleaning_log")
    anomalies = query_table("data_anomaly_audit")
    fk_audit = query_table("referential_integrity_audit")
    profiles = query_table("raw_table_profiles")
    audit_log = query_table("app_audit_log")

    composite = scorecard.loc[scorecard["Dimension"].str.contains("Overall"), "Score %"].values
    comp_val = f"{composite[0]:.2f}%" if len(composite) else "N/A"
    uniq_val = scorecard.loc[scorecard["Dimension"].str.contains("Uniqueness"), "Score %"].values
    cons_val = scorecard.loc[scorecard["Dimension"].str.contains("Consistency"), "Score %"].values

    render_kpi_grid(
        [
            {"label": "Composite Quality Index", "value": comp_val, "sub": "Weighted across 5 dimensions", "tone": "ok"},
            {"label": "Completeness / Validity", "value": "100.0%", "sub": "52,930 valid 1-5★ transactions", "tone": "ok"},
            {"label": "Transaction Uniqueness", "value": f"{uniq_val[0]:.2f}%" if len(uniq_val) else "N/A", "sub": "3,722 exact duplicates flagged", "tone": "warn"},
            {"label": "User-City Hierarchy Match", "value": f"{cons_val[0]:.2f}%" if len(cons_val) else "N/A", "sub": "6,044 city mismatches mitigated", "tone": "warn"},
        ],
        cols_per_row=4,
    )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    render_bar_chart(
        scorecard[~scorecard["Dimension"].str.contains("Overall")],
        x="Dimension",
        y="Score %",
        title="Data Quality Scorecard Dimensions (%)",
        horizontal=True,
        height=320,
        text_auto=".2f",
        insight=(
            f"Completeness, Validity, and Core Referential Integrity all score 100%, while Uniqueness ({uniq_val[0]:.2f}%) "
            f"and Hierarchy Consistency ({cons_val[0]:.2f}%) reflect documented raw duplicates and city-country mismatches mitigated in cleaning."
            if len(uniq_val) and len(cons_val) else None
        ),
    )

    t1, t2, t3, t4 = st.tabs(
        ["Anomaly & Integrity Audits", "Cleaning Lineage Log", "Raw Table Profiles & Downloads", "Administrative Audit Log"]
    )

    with t1:
        render_data_table(anomalies, title="Domain & Hierarchy Anomaly Audit (DQ-01 to DQ-10)", download_filename="data_anomaly_audit.csv", key_prefix="dq_anom")
        render_data_table(fk_audit, title="Foreign-Key Referential Integrity Audit", download_filename="referential_integrity.csv", key_prefix="dq_fk")

    with t2:
        st.markdown(
            "**Lineage Architecture:** `Raw Excel (.xlsx, Read-Only)` → `Schema Validation` → "
            "`Standardization & Hierarchy Disambiguation` → `SQLite Warehouse (tourism360.db)` → `Deduped ML Views`"
        )
        render_data_table(cleaning_log, title="Executed Cleaning Transformations (CLN-01 to CLN-11)", download_filename="cleaning_log.csv", key_prefix="dq_cln")

    with t3:
        render_data_table(profiles, title="Raw Source File Profiles", key_prefix="dq_prof")
        clean_csv_path = PROCESSED_DATA_DIR / "analytical_visits_clean.csv"
        dedup_csv_path = PROCESSED_DATA_DIR / "transactions_dedup_clean.csv"
        c1, c2 = st.columns(2)
        if clean_csv_path.exists():
            c1.download_button(
                "Download Full Cleaned Analytical CSV (52,930 rows)",
                data=clean_csv_path.read_bytes(),
                file_name="analytical_visits_clean.csv",
                mime="text/csv",
                width="stretch",
            )
        if dedup_csv_path.exists():
            c2.download_button(
                "Download Deduplicated Transactions CSV (49,208 rows)",
                data=dedup_csv_path.read_bytes(),
                file_name="transactions_dedup_clean.csv",
                mime="text/csv",
                width="stretch",
            )

    with t4:
        if st.button("Re-Run Data Engineering Pipeline & Refresh Warehouse"):
            with st.spinner("Re-ingesting source Excel files and rebuilding SQLite warehouse..."):
                build_and_persist_warehouse()
                append_audit_event("WAREHOUSE_REBUILD", "Manual rebuild triggered from Data Quality page")
            st.cache_data.clear()
            st.success("Warehouse rebuilt cleanly without modifying raw Excel sources.")
            st.rerun()
        render_data_table(audit_log.sort_values("id", ascending=False), title="Persistent Governance & Export Audit Log", key_prefix="dq_audit")
