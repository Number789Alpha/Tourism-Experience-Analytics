"""
Reusable Plotly chart wrappers with cohesive enterprise color palettes,
chart insight captions below every visualization, and interactive table helpers.
"""

from __future__ import annotations

from html import escape
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from components.theme import (
    CHART_SEQUENCE,
    HEATMAP_VIBRANT,
    OCEAN_GRADIENT,
    get_palette,
    style_plotly_figure,
)


def render_chart_insight(text: Optional[str]) -> None:
    """Render a concise explanatory caption directly below any chart."""
    if not text:
        return
    st.markdown(
        f'<div class="t360-chart-note"><b>What this graph tells us:</b> {escape(text)}</div>',
        unsafe_allow_html=True,
    )


def render_bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    color: Optional[str] = None,
    horizontal: bool = False,
    height: int = 380,
    text_auto: str | bool = ".2s",
    insight: Optional[str] = None,
) -> None:
    if df.empty:
        st.info(f"No data available for '{title}' under current filters.")
        return
    if horizontal:
        if color:
            fig = px.bar(df, x=y, y=x, color=color, orientation="h", text_auto=text_auto, color_discrete_sequence=CHART_SEQUENCE)
        else:
            fig = px.bar(df, x=y, y=x, color=y, orientation="h", text_auto=text_auto, color_continuous_scale=OCEAN_GRADIENT)
            fig.update_coloraxes(showscale=False)
        fig.update_yaxes(autorange="reversed")
    else:
        if color:
            fig = px.bar(df, x=x, y=y, color=color, text_auto=text_auto, color_discrete_sequence=CHART_SEQUENCE)
        else:
            fig = px.bar(df, x=x, y=y, color=y, text_auto=text_auto, color_continuous_scale=OCEAN_GRADIENT)
            fig.update_coloraxes(showscale=False)
    fig.update_traces(marker_line_width=0, opacity=0.93)
    st.plotly_chart(style_plotly_figure(fig, height=height, title=title), width="stretch")
    render_chart_insight(insight)


def render_line_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    color: Optional[str] = None,
    height: int = 370,
    markers: bool = True,
    insight: Optional[str] = None,
) -> None:
    if df.empty:
        st.info(f"No trend data available for '{title}' under current filters.")
        return
    fig = px.line(
        df,
        x=x,
        y=y,
        color=color,
        markers=markers,
        line_shape="spline",
        color_discrete_sequence=CHART_SEQUENCE,
    )
    if color is None:
        fig.update_traces(
            line=dict(width=3, color=CHART_SEQUENCE[0]),
            marker=dict(size=7, color=CHART_SEQUENCE[3], line=dict(width=1.5, color="#0F172A")),
            fill="tozeroy",
            fillcolor="rgba(6, 182, 212, 0.14)",
        )
    else:
        fig.update_traces(line=dict(width=2.5), marker=dict(size=6))
    st.plotly_chart(style_plotly_figure(fig, height=height, title=title), width="stretch")
    render_chart_insight(insight)


def render_donut_chart(
    df: pd.DataFrame,
    names: str,
    values: str,
    title: str,
    height: int = 370,
    insight: Optional[str] = None,
) -> None:
    if df.empty:
        st.info(f"No distribution data available for '{title}'.")
        return
    p = get_palette()
    fig = px.pie(df, names=names, values=values, hole=0.56, color_discrete_sequence=CHART_SEQUENCE)
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        marker=dict(line=dict(color=p["bg"], width=2)),
        pull=[0.04 if i == 0 else 0 for i in range(len(df))],
    )
    st.plotly_chart(style_plotly_figure(fig, height=height, title=title), width="stretch")
    render_chart_insight(insight)


def render_choropleth_country_map(
    df: pd.DataFrame,
    country_col: str,
    value_col: str,
    title: str,
    hover_cols: Optional[list[str]] = None,
    height: int = 440,
    insight: Optional[str] = None,
) -> None:
    if df.empty:
        st.info("No geographic origin data available under current filters.")
        return
    plot_df = df[~df[country_col].isin(["Asia", "Europe", "Unspecified"])].copy()
    if plot_df.empty:
        st.info("No country-level records to map after excluding continent placeholders.")
        return
    fig = px.choropleth(
        plot_df,
        locations=country_col,
        locationmode="country names",
        color=value_col,
        hover_name=country_col,
        hover_data=hover_cols or [value_col],
        color_continuous_scale=OCEAN_GRADIENT,
    )
    fig.update_geos(
        showcoastlines=True,
        coastlinecolor="rgba(148,163,184,0.35)",
        showland=True,
        landcolor="rgba(30,41,59,0.28)",
        bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(style_plotly_figure(fig, height=height, title=title), width="stretch")
    render_chart_insight(insight)


def render_heatmap_matrix(
    matrix_df: pd.DataFrame,
    title: str,
    color_scale: str | list[str] = HEATMAP_VIBRANT,
    height: int = 420,
    text_auto: str = ".1f",
    insight: Optional[str] = None,
) -> None:
    if matrix_df.empty:
        st.info(f"No matrix data available for '{title}'.")
        return
    fig = px.imshow(
        matrix_df,
        text_auto=text_auto,
        aspect="auto",
        color_continuous_scale=color_scale,
    )
    st.plotly_chart(style_plotly_figure(fig, height=height, title=title), width="stretch")
    render_chart_insight(insight)


def render_data_table(
    df: pd.DataFrame,
    title: Optional[str] = None,
    download_filename: Optional[str] = None,
    searchable: bool = False,
    key_prefix: str = "tbl",
    max_rows: int = 500,
) -> None:
    """Display interactive table with optional search box and instant CSV download."""
    if title:
        st.markdown(f"<div class='t360-section-title'>{title}</div>", unsafe_allow_html=True)
    if df.empty:
        st.info("No records match the current selection.")
        return

    view_df = df
    if searchable:
        q = st.text_input("Search table", key=f"{key_prefix}_search", placeholder="Type to filter rows...")
        if q.strip():
            mask = view_df.astype(str).apply(lambda col: col.str.contains(q.strip(), case=False, na=False)).any(axis=1)
            view_df = view_df[mask]

    st.dataframe(view_df.head(max_rows), width="stretch", hide_index=True)
    if len(view_df) > max_rows:
        st.caption(f"Showing top {max_rows:,} of {len(view_df):,} rows. Download CSV for full dataset.")
    if download_filename:
        st.download_button(
            label="Download CSV",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name=download_filename,
            mime="text/csv",
            key=f"{key_prefix}_dl",
        )
