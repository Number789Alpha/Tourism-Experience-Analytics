"""
Enterprise SaaS theme system for Tourism360 (Dark Mode default + Light Mode toggle).
Provides consistent CSS tokens and Plotly layout styling.
"""

from __future__ import annotations

from typing import Dict

import plotly.graph_objects as go
import streamlit as st

PALETTES: Dict[str, Dict[str, str]] = {
    "dark": {
        "bg": "#0B1120",
        "surface": "#111827",
        "surface_alt": "#1E293B",
        "border": "#26334D",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "accent": "#38BDF8",
        "accent_2": "#818CF8",
        "success": "#10B981",
        "warning": "#F59E0B",
        "danger": "#EF4444",
        "grid": "rgba(148, 163, 184, 0.14)",
    },
    "light": {
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "border": "#E2E8F0",
        "text": "#0F172A",
        "muted": "#475569",
        "accent": "#0284C7",
        "accent_2": "#4F46E5",
        "success": "#059669",
        "warning": "#D97706",
        "danger": "#DC2626",
        "grid": "rgba(15, 23, 42, 0.08)",
    },
}

CHART_SEQUENCE = [
    "#06B6D4",  # Vibrant Cyan
    "#8B5CF6",  # Royal Violet
    "#10B981",  # Emerald Mint
    "#F59E0B",  # Warm Amber Gold
    "#EC4899",  # Rose Magenta
    "#3B82F6",  # Electric Cobalt
    "#14B8A6",  # Deep Teal
    "#F97316",  # Coral Sunset
    "#A855F7",  # Amethyst
    "#84CC16",  # Fresh Lime
]

OCEAN_GRADIENT = ["#0E7490", "#06B6D4", "#34D399", "#FBBF24"]
HEATMAP_VIBRANT = ["#0F172A", "#1D4ED8", "#06B6D4", "#10B981", "#FBBF24"]
HEATMAP_WARM = ["#1E1B4B", "#7C3AED", "#EC4899", "#F97316", "#FDE047"]


def get_theme_mode() -> str:
    return st.session_state.get("theme_mode", "dark")


def get_palette() -> Dict[str, str]:
    return PALETTES[get_theme_mode()]


def inject_enterprise_css() -> None:
    """Inject clean, commercial SaaS styling matching active dark/light theme."""
    p = get_palette()
    css = f"""
    <style>
        .stApp {{
            background-color: {p["bg"]};
            color: {p["text"]};
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {p["surface"]};
            border-right: 1px solid {p["border"]};
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }}
        .t360-hero {{
            background: linear-gradient(135deg, {p["surface"]} 0%, {p["surface_alt"]} 100%);
            border: 1px solid {p["border"]};
            border-left: 4px solid {p["accent"]};
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
        }}
        .t360-hero h1 {{
            margin: 0 0 0.35rem 0;
            font-size: 1.6rem;
            font-weight: 700;
            color: {p["text"]};
            letter-spacing: -0.02em;
        }}
        .t360-hero p {{
            margin: 0;
            color: {p["muted"]};
            font-size: 0.94rem;
            line-height: 1.45;
        }}
        .t360-kpi {{
            background-color: {p["surface"]};
            border: 1px solid {p["border"]};
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            height: 100%;
            transition: border-color 0.15s ease;
        }}
        .t360-kpi:hover {{
            border-color: {p["accent"]};
        }}
        .t360-kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {p["muted"]};
            margin-bottom: 0.35rem;
        }}
        .t360-kpi-value {{
            font-size: 1.45rem;
            font-weight: 700;
            color: {p["text"]};
            line-height: 1.2;
        }}
        .t360-kpi-sub {{
            font-size: 0.78rem;
            color: {p["muted"]};
            margin-top: 0.35rem;
        }}
        .t360-badge {{
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
        }}
        .t360-badge-ok {{ background: rgba(16,185,129,0.16); color: {p["success"]}; }}
        .t360-badge-warn {{ background: rgba(245,158,11,0.16); color: {p["warning"]}; }}
        .t360-badge-bad {{ background: rgba(239,68,68,0.16); color: {p["danger"]}; }}
        .t360-badge-info {{ background: rgba(56,189,248,0.16); color: {p["accent"]}; }}
        .t360-card {{
            background-color: {p["surface"]};
            border: 1px solid {p["border"]};
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
        }}
        .t360-section-title {{
            font-size: 1.05rem;
            font-weight: 600;
            color: {p["text"]};
            margin: 0.8rem 0 0.55rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 1px solid {p["border"]};
        }}
        .t360-about-page {{
            background-color: {p["surface"]};
            border: 1px solid {p["border"]};
            border-left: 3px solid {p["accent_2"]};
            border-radius: 8px;
            padding: 0.65rem 1rem;
            margin: -0.65rem 0 1.05rem 0;
            font-size: 0.88rem;
            color: {p["text"]};
            line-height: 1.45;
        }}
        .t360-about-page span {{
            color: {p["accent"]};
            font-weight: 600;
            text-transform: uppercase;
            font-size: 0.75rem;
            letter-spacing: 0.04em;
            margin-right: 0.45rem;
        }}
        .t360-chart-note {{
            background-color: {p["surface_alt"]};
            border: 1px solid {p["border"]};
            border-left: 3px solid {p["accent"]};
            border-radius: 8px;
            padding: 0.5rem 0.85rem;
            margin: -0.45rem 0 1rem 0;
            font-size: 0.83rem;
            color: {p["text"]};
            line-height: 1.4;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.4rem;
            border-bottom: 1px solid {p["border"]};
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px 8px 0 0;
            padding: 0.45rem 0.9rem;
            font-weight: 500;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def style_plotly_figure(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    """Apply consistent enterprise dark/light styling to a Plotly figure."""
    p = get_palette()
    fig.update_layout(
        template="plotly_dark" if get_theme_mode() == "dark" else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color=p["text"], size=12),
        title=dict(text=title, font=dict(size=15, color=p["text"])) if title else None,
        height=height,
        margin=dict(l=20, r=20, t=46 if title else 24, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hoverlabel=dict(bgcolor=p["surface_alt"], font_color=p["text"], bordercolor=p["border"]),
    )
    fig.update_xaxes(gridcolor=p["grid"], zerolinecolor=p["grid"])
    fig.update_yaxes(gridcolor=p["grid"], zerolinecolor=p["grid"])
    return fig
