"""Module 13: Interactive Data Explorer & Data Dictionary."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sqlalchemy import text

from components.charts import render_data_table
from components.kpi_cards import render_page_header
from database.connection import get_engine
from database.queries import query_table


WAREHOUSE_TABLES = [
    "analytical_visits",
    "fact_transactions",
    "dim_user",
    "dim_item",
    "dim_catalog_extended",
    "dim_country",
    "dim_region",
    "dim_continent",
    "dim_city",
    "dim_mode",
    "dim_type",
]


def render(df: pd.DataFrame, filter_desc: str) -> None:
    render_page_header(
        "Data Explorer & Dictionary",
        f"Browse SQL warehouse tables, drill through filtered visit records, and inspect the complete Tourism360 data dictionary. Scope: {filter_desc}",
        badge="SQL Warehouse & Self-Service Exploration",
        about=(
            "This self-service workspace enables analysts to search filtered visit records, inspect every normalized SQL warehouse table, "
            "run safe read-only SELECT queries against SQLite, and review the source-to-warehouse data dictionary."
        ),
    )

    tab_drill, tab_tables, tab_sql, tab_dict = st.tabs(
        ["Filtered Visits Drill-Through", "SQL Warehouse Tables", "Read-Only SQL Inspector", "Data Dictionary & Lineage"]
    )

    with tab_drill:
        cols_default = [
            "TransactionId", "UserId", "VisitYear", "VisitMonth", "VisitModeName",
            "UserContinent", "UserCountry", "Attraction", "AttractionType", "DestinationCity", "Rating",
        ]
        avail_cols = [c for c in cols_default if c in df.columns]
        render_data_table(
            df[avail_cols] if avail_cols else df,
            title=f"Filtered Visit Records ({len(df):,} rows)",
            download_filename="filtered_visits_drillthrough.csv",
            searchable=True,
            key_prefix="exp_drill",
            max_rows=500,
        )

    with tab_tables:
        sel_tbl = st.selectbox("Select Warehouse Table", WAREHOUSE_TABLES, key="exp_tbl_sel")
        lim = st.slider("Preview Row Limit", 50, 2000, 300, step=50, key="exp_lim")
        tdf = query_table(sel_tbl, limit=lim)
        render_data_table(tdf, title=f"Table Preview: {sel_tbl}", download_filename=f"{sel_tbl}_preview.csv", searchable=True, key_prefix="exp_wtbl")

    with tab_sql:
        st.caption("Execute read-only SELECT queries against the SQLite warehouse (`tourism360.db`).")
        default_sql = (
            "SELECT DestinationCity, AttractionType, COUNT(*) AS visits, ROUND(AVG(Rating), 3) AS avg_rating\n"
            "FROM analytical_visits\n"
            "WHERE is_exact_duplicate = 0\n"
            "GROUP BY DestinationCity, AttractionType\n"
            "ORDER BY visits DESC\n"
            "LIMIT 20;"
        )
        sql_input = st.text_area("SQL Query (SELECT only)", value=default_sql, height=130)
        if st.button("Run Read-Only SQL Query", type="primary"):
            cleaned = sql_input.strip().rstrip(";")
            upper_sql = cleaned.upper()
            forbidden = ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "REPLACE", "ATTACH", "PRAGMA")
            if not upper_sql.startswith("SELECT"):
                st.error("Only SELECT queries are permitted in the Data Explorer.")
            elif any(f" {kw} " in f" {upper_sql} " for kw in forbidden):
                st.error("Write/DDL statements are blocked in the Data Explorer.")
            else:
                try:
                    with get_engine().connect() as conn:
                        res_df = pd.read_sql_query(text(cleaned), conn)
                    render_data_table(res_df, title="SQL Query Results", download_filename="sql_query_results.csv", key_prefix="exp_sql_out")
                except Exception as exc:
                    st.error(f"SQL execution error: {exc}")

    with tab_dict:
        dict_rows = [
            {"Table": "Transaction.xlsx -> fact_transactions", "Key": "TransactionId (PK)", "Description": "Visit transactions (52,930 raw; 49,208 exact-deduped) spanning 2013-2022, Ratings 1-5."},
            {"Table": "User.xlsx -> dim_user", "Key": "UserId (PK)", "Description": "33,530 tourist origin profiles (ContinentId, RegionId, CountryId, CityId). User.CountryId is authoritative."},
            {"Table": "Item.xlsx -> dim_item", "Key": "AttractionId (PK)", "Description": "30 transacted attractions mapped to Bali, Malang, and Yogyakarta (Indonesia)."},
            {"Table": "Updated_Item.xlsx -> dim_catalog_extended", "Key": "AttractionId (PK)", "Description": "1,698 catalog items (30 transacted + 1,668 untransacted synthetic catalog rows)."},
            {"Table": "Mode.xlsx -> dim_mode", "Key": "VisitModeId (PK)", "Description": "Business (1), Couples (2), Family (3), Friends (4), Solo (5), Unspecified (0)."},
            {"Table": "Type.xlsx -> dim_type", "Key": "AttractionTypeId (PK)", "Description": "17 attraction categories (Beaches, Religious Sites, Water Parks, Volcanos, etc.)."},
            {"Table": "Continent / Region / Country / City", "Key": "Geography Lookup", "Description": "6 Continents, 22 Regions, 165 Countries, 9,143 Cities."},
        ]
        render_data_table(pd.DataFrame(dict_rows), title="Tourism360 Source & Warehouse Data Dictionary", key_prefix="exp_dict")
