"""
Tourism360 – Enterprise Tourism Intelligence & Experience Analytics Platform.
Main Streamlit application entrypoint and navigation router.
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import streamlit as st

st.set_page_config(
    page_title="Tourism360 | Enterprise Tourism Intelligence",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

from components.filters import describe_active_filters, render_global_filters
from components.sidebar import render_sidebar
from components.theme import inject_enterprise_css
from config.settings import DEFAULT_SQLITE_PATH
from database.connection import check_database_health
from database.queries import query_analytical_visits, query_filter_options
from database.schema import build_and_persist_warehouse
from pages import (
    attraction_analytics,
    attraction_recommendation,
    business_insights,
    data_explorer,
    data_quality,
    executive_overview,
    performance_monitoring,
    rating_prediction,
    reporting_center,
    statistical_analysis,
    tourism_demographics,
    tourist_behavior,
    visit_mode_analytics,
    visit_mode_classification,
)


@st.cache_resource(show_spinner="Initializing Tourism360 SQL Warehouse...")
def _ensure_warehouse_ready() -> bool:
    if not DEFAULT_SQLITE_PATH.exists():
        build_and_persist_warehouse()
    return check_database_health()


@st.cache_data(ttl=600, show_spinner=False)
def _load_filter_options():
    return query_filter_options()


@st.cache_data(ttl=300, show_spinner="Querying SQL warehouse...")
def _load_filtered_visits(filters_tuple: tuple):
    filters = dict(filters_tuple)
    # Convert tuple-encoded lists back for query helper
    parsed = {
        k: list(v) if isinstance(v, tuple) and k != "rating_range" else v
        for k, v in filters.items()
    }
    return query_analytical_visits(parsed)


def main() -> None:
    db_healthy = _ensure_warehouse_ready()
    selected_page = render_sidebar(db_healthy)
    inject_enterprise_css()

    options = _load_filter_options()
    filters = render_global_filters(options)
    filter_desc = describe_active_filters(filters)

    # Hashable key for Streamlit caching
    cache_key = tuple(
        (k, tuple(v) if isinstance(v, list) else tuple(v) if isinstance(v, tuple) else v)
        for k, v in sorted(filters.items())
    )
    df = _load_filtered_visits(cache_key)

    page_map = {
        "Executive Overview": executive_overview.render,
        "Tourism Demographics": tourism_demographics.render,
        "Attraction Analytics": attraction_analytics.render,
        "Tourist Behavior Analytics": tourist_behavior.render,
        "Visit Mode Analytics": visit_mode_analytics.render,
        "Performance Monitoring & Forecasting": performance_monitoring.render,
        "Statistical Analysis": statistical_analysis.render,
        "Business Intelligence & Insights": business_insights.render,
        "Rating Prediction": rating_prediction.render,
        "Visit Mode Classification": visit_mode_classification.render,
        "Attraction Recommendation": attraction_recommendation.render,
        "Reporting Center": reporting_center.render,
        "Data Explorer": data_explorer.render,
        "Data Quality & Monitoring": data_quality.render,
    }

    renderer = page_map.get(selected_page, executive_overview.render)
    try:
        renderer(df, filter_desc)
    except Exception as exc:
        st.error(f"An error occurred while rendering '{selected_page}': {exc}")
        st.exception(exc)


if __name__ == "__main__":
    main()
