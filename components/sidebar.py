"""
Branded sidebar navigation, theme switcher, deduplication toggle, and DB health status.
"""

from __future__ import annotations

from typing import List, Tuple

import streamlit as st

NAV_SECTIONS: List[Tuple[str, List[str]]] = [
    (
        "Management BI & Monitoring",
        [
            "Executive Overview",
            "Tourism Demographics",
            "Attraction Analytics",
            "Tourist Behavior Analytics",
            "Visit Mode Analytics",
            "Performance Monitoring & Forecasting",
            "Statistical Analysis",
            "Business Intelligence & Insights",
        ],
    ),
    (
        "Tourist ML & Recommendation Studio",
        [
            "Rating Prediction",
            "Visit Mode Classification",
            "Attraction Recommendation",
        ],
    ),
    (
        "Data Governance & Reporting",
        [
            "Reporting Center",
            "Data Explorer",
            "Data Quality & Monitoring",
        ],
    ),
]

ALL_PAGES: List[str] = [page for _, pages in NAV_SECTIONS for page in pages]


def render_sidebar(db_healthy: bool) -> str:
    """Render branded navigation and global platform controls."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Executive Overview"
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "dark"
    if "f_dedup_exact" not in st.session_state:
        st.session_state["f_dedup_exact"] = False

    st.sidebar.markdown("## Tourism360")
    st.sidebar.caption("Enterprise Tourism Intelligence & Experience Analytics")

    # Quick section + page navigation
    flat_options: List[str] = []
    for section, pages in NAV_SECTIONS:
        for p in pages:
            flat_options.append(p)

    selected_page = st.sidebar.radio(
        "Navigation",
        flat_options,
        index=flat_options.index(st.session_state["active_page"])
        if st.session_state["active_page"] in flat_options
        else 0,
        key="nav_radio",
        format_func=lambda p: p,
    )
    st.session_state["active_page"] = selected_page

    st.sidebar.divider()
    col1, col2 = st.sidebar.columns(2)
    with col1:
        is_dark = st.toggle("Dark Theme", value=(st.session_state["theme_mode"] == "dark"))
        st.session_state["theme_mode"] = "dark" if is_dark else "light"
    with col2:
        st.toggle(
            "Dedup Visits",
            key="f_dedup_exact",
            help="Exclude 3,722 exact duplicate (User, Attraction, Year, Month, Mode, Rating) rows.",
        )

    status_label = "SQL Warehouse: Connected" if db_healthy else "SQL Warehouse: Offline"
    st.sidebar.caption(status_label)
    return selected_page
