"""
Global dynamic filter controls with Streamlit session_state management and Reset All.
"""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

FILTER_KEYS = [
    "f_years",
    "f_months",
    "f_continents",
    "f_regions",
    "f_countries",
    "f_destination_cities",
    "f_attraction_types",
    "f_attractions",
    "f_visit_modes",
    "f_rating_range",
    "f_exclude_covid",
    "f_dedup_exact",
]


def init_filter_state() -> None:
    defaults: Dict[str, Any] = {
        "f_years": [],
        "f_months": [],
        "f_continents": [],
        "f_regions": [],
        "f_countries": [],
        "f_destination_cities": [],
        "f_attraction_types": [],
        "f_attractions": [],
        "f_visit_modes": [],
        "f_rating_range": (1, 5),
        "f_exclude_covid": False,
        "f_dedup_exact": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_all_filters() -> None:
    st.session_state["f_years"] = []
    st.session_state["f_months"] = []
    st.session_state["f_continents"] = []
    st.session_state["f_regions"] = []
    st.session_state["f_countries"] = []
    st.session_state["f_destination_cities"] = []
    st.session_state["f_attraction_types"] = []
    st.session_state["f_attractions"] = []
    st.session_state["f_visit_modes"] = []
    st.session_state["f_rating_range"] = (1, 5)
    st.session_state["f_exclude_covid"] = False


def render_global_filters(options: Dict[str, List[Any]]) -> Dict[str, Any]:
    """Render sidebar global filters and return normalized filter dict for SQL queries."""
    init_filter_state()

    with st.sidebar.expander("Global Analytical Filters", expanded=False):
        st.caption("Filters apply dynamically across BI dashboards, KPIs, and statistical tests.")
        st.multiselect("Visit Year", options.get("years", []), key="f_years")
        st.multiselect("Visit Month", options.get("months", []), key="f_months")
        st.multiselect("Tourist Origin Continent", options.get("continents", []), key="f_continents")
        st.multiselect("Tourist Origin Region", options.get("regions", []), key="f_regions")
        st.multiselect("Tourist Origin Country", options.get("countries", []), key="f_countries")
        st.multiselect("Destination City", options.get("destination_cities", []), key="f_destination_cities")
        st.multiselect("Attraction Category", options.get("attraction_types", []), key="f_attraction_types")
        st.multiselect("Attraction", options.get("attractions", []), key="f_attractions")
        st.multiselect("Visit Mode", options.get("visit_modes", []), key="f_visit_modes")
        st.slider("Rating Range", min_value=1, max_value=5, key="f_rating_range")
        st.checkbox("Exclude COVID-19 Years (2020-2022)", key="f_exclude_covid")
        st.button("Reset All Filters", on_click=reset_all_filters, width="stretch")

    return {
        "years": st.session_state["f_years"],
        "months": st.session_state["f_months"],
        "continents": st.session_state["f_continents"],
        "regions": st.session_state["f_regions"],
        "countries": st.session_state["f_countries"],
        "destination_cities": st.session_state["f_destination_cities"],
        "attraction_types": st.session_state["f_attraction_types"],
        "attractions": st.session_state["f_attractions"],
        "visit_modes": st.session_state["f_visit_modes"],
        "rating_range": st.session_state["f_rating_range"],
        "exclude_covid": st.session_state["f_exclude_covid"],
        "deduplicate_exact": st.session_state["f_dedup_exact"],
    }


def describe_active_filters(filters: Dict[str, Any]) -> str:
    """Summarize active filters for display banners and exported report metadata."""
    parts: List[str] = []
    labels = [
        ("years", "Years"),
        ("months", "Months"),
        ("continents", "Continents"),
        ("regions", "Regions"),
        ("countries", "Countries"),
        ("destination_cities", "Destinations"),
        ("attraction_types", "Categories"),
        ("attractions", "Attractions"),
        ("visit_modes", "Visit Modes"),
    ]
    for k, lbl in labels:
        if filters.get(k):
            vals = ", ".join(map(str, filters[k][:4]))
            suffix = f" (+{len(filters[k]) - 4} more)" if len(filters[k]) > 4 else ""
            parts.append(f"{lbl}: {vals}{suffix}")
    rr = filters.get("rating_range", (1, 5))
    if tuple(rr) != (1, 5):
        parts.append(f"Rating: {rr[0]}-{rr[1]}★")
    if filters.get("exclude_covid"):
        parts.append("Excluding 2020-2022")
    if filters.get("deduplicate_exact"):
        parts.append("Exact Duplicates Removed (49,208 base)")
    return " | ".join(parts) if parts else "All Records (2013-2022, No Active Sub-Filters)"
