"""Module 6 (Enhanced): Tourism Performance Monitoring, Anomaly Alerts & Trend Forecasting."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics.attraction_analysis import analyze_attractions
from analytics.forecasting import detect_monitoring_alerts, evaluate_and_forecast_visits
from components.charts import render_chart_insight, render_data_table
from components.kpi_cards import render_kpi_grid, render_page_header
from components.theme import CHART_SEQUENCE, get_palette, style_plotly_figure
from config.settings import DEFAULT_KPI_TARGETS
from utils.formatting import fmt_int


def render(df: pd.DataFrame, filter_desc: str) -> None:
    render_page_header(
        "Performance Monitoring & Forecasting",
        f"Operational threshold alerts, rating/activity anomaly detection, and structural trend forecasting. Scope: {filter_desc}",
        badge="Operational Intelligence & Forecasting",
        about=(
            "This operations & planning page monitors attraction quality thresholds, flags statistical surges or drops in monthly visits/ratings, "
            "and provides COVID-aware Holt-Winters time-series forecasts with out-of-sample backtesting and 95% confidence bands."
        ),
    )

    if df.empty:
        st.warning("No records match the active filters.")
        return

    tab_mon, tab_fc = st.tabs(["Performance Monitoring & Alerts", "Trend & Visit Forecasting (2013-2022)"])

    with tab_mon:
        with st.expander("Configure Alert Thresholds", expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            max_low = c1.number_input("Max Low-Rating % (1-2★)", 1.0, 50.0, float(DEFAULT_KPI_TARGETS["max_low_rating_rate_pct"]), 0.5)
            min_vis = c2.number_input("Min Attraction Visits", 10, 5000, int(DEFAULT_KPI_TARGETS["min_attraction_visits"]), 50)
            r_z = c3.number_input("Rating Z-Score Alert (<)", -3.0, 0.0, float(DEFAULT_KPI_TARGETS["rating_drop_z_threshold"]), 0.1)
            v_z = c4.number_input("Visit Anomaly |Z| (>)", 1.0, 4.0, float(DEFAULT_KPI_TARGETS["visit_spike_z_threshold"]), 0.1)

        thresholds = {
            "max_low_rating_rate_pct": max_low,
            "min_attraction_visits": min_vis,
            "rating_drop_z_threshold": r_z,
            "visit_spike_z_threshold": v_z,
        }
        mon = detect_monitoring_alerts(df, thresholds=thresholds)
        alerts_df = mon["alerts"]
        monthly_df = mon["monthly_anomalies"]
        dest_df = analyze_attractions(df)["destinations"]

        hi_cnt = int((alerts_df["Severity"] == "High").sum()) if not alerts_df.empty else 0
        med_cnt = int((alerts_df["Severity"] == "Medium").sum()) if not alerts_df.empty else 0
        anom_mos = int(monthly_df["is_anomaly"].sum()) if not monthly_df.empty and "is_anomaly" in monthly_df else 0

        render_kpi_grid(
            [
                {"label": "Total Active Alerts", "value": fmt_int(len(alerts_df)), "sub": "Based on observed metrics & thresholds", "tone": "warn" if len(alerts_df) else "ok"},
                {"label": "High-Severity Alerts", "value": fmt_int(hi_cnt), "sub": "Quality / dissatisfaction triggers", "tone": "bad" if hi_cnt else "ok"},
                {"label": "Medium-Severity Alerts", "value": fmt_int(med_cnt), "sub": "Rating or volume shifts", "tone": "warn" if med_cnt else "ok"},
                {"label": "Anomalous Months", "value": fmt_int(anom_mos), "sub": f"Across {len(monthly_df)} observed months", "tone": "info"},
            ],
            cols_per_row=4,
        )

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

        if not monthly_df.empty:
            p = get_palette()
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=monthly_df["VisitDate"],
                    y=monthly_df["visits"],
                    mode="lines",
                    name="Monthly Visits",
                    line=dict(color=CHART_SEQUENCE[0], width=2.5),
                    fill="tozeroy",
                    fillcolor="rgba(6, 182, 212, 0.12)",
                )
            )
            anom_pts = monthly_df[monthly_df["is_anomaly"]]
            if not anom_pts.empty:
                fig.add_trace(
                    go.Scatter(
                        x=anom_pts["VisitDate"],
                        y=anom_pts["visits"],
                        mode="markers",
                        name="Detected Anomaly",
                        marker=dict(color=p["danger"], size=10, symbol="diamond", line=dict(width=1.5, color="#FFFFFF")),
                    )
                )
            st.plotly_chart(style_plotly_figure(fig, height=370, title="Monthly Visitor Volume & Detected Statistical Anomalies"), width="stretch")
            render_chart_insight(
                f"The cyan series tracks monthly visitor demand across {len(monthly_df)} months; crimson diamonds flag {anom_mos} "
                f"statistically unusual months where visit volume or rating deviated beyond configured z-score thresholds."
            )

        render_data_table(dest_df, title="Destination Performance Scorecards (Bali, Malang, Yogyakarta)", key_prefix="mon_dest")
        render_data_table(alerts_df, title="Active Performance Alerts (With Period & Supporting Evidence)", download_filename="performance_alerts.csv", searchable=True, key_prefix="mon_alerts")

    with tab_fc:
        c_opt1, c_opt2 = st.columns(2)
        horizon = c_opt1.slider("Forecast Horizon (Months)", 3, 24, 12)
        excl_covid = c_opt2.checkbox(
            "Fit Pre-COVID Structural Baseline (2013-2019)",
            value=True,
            help="Recommended: 2020-2022 visits dropped >90% due to pandemic travel restrictions; fitting across that break distorts seasonal forecasts.",
        )

        fc = evaluate_and_forecast_visits(df, horizon_months=horizon, exclude_covid_for_baseline=excl_covid)
        if not fc.get("suitable"):
            st.warning(fc.get("reason", "Insufficient historical series for forecasting."))
        else:
            bt = fc["backtest_metrics"]
            st.warning(
                f"**Forecast Suitability & COVID-19 Caveat:** {fc['reliability']}. "
                + " ".join(fc["suitability_notes"])
                + " Forecasts reflect statistical trend continuation under stable conditions and must NOT be treated as guaranteed future demand."
            )

            render_kpi_grid(
                [
                    {"label": "Forecasting Method", "value": "Holt-Winters" if "Holt" in fc["method"] else "Seasonal Naive", "sub": fc["regime"]},
                    {"label": "Holdout Backtest MAE", "value": f"{bt['MAE']:,.1f}", "sub": f"{bt['Holdout Months']}-month out-of-sample"},
                    {"label": "Holdout Backtest RMSE", "value": f"{bt['RMSE']:,.1f}", "sub": "Root Mean Squared Error"},
                    {"label": "Holdout Backtest MAPE", "value": f"{bt['MAPE %']:.1f}%" if bt["MAPE %"] is not None else "N/A", "sub": fc["reliability"], "tone": "warn"},
                ],
                cols_per_row=4,
            )

            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

            hist = fc["history"]
            bt_df = fc["backtest"]
            fut_df = fc["forecast"]

            fig_fc = go.Figure()
            fig_fc.add_trace(go.Scatter(x=hist["Date"], y=hist["Actual"], mode="lines", name="Observed Visits", line=dict(color=CHART_SEQUENCE[0], width=2.5)))
            fig_fc.add_trace(go.Scatter(x=bt_df["Date"], y=bt_df["Forecast"], mode="lines+markers", name="Holdout Backtest Forecast", line=dict(color=CHART_SEQUENCE[3], dash="dot", width=2.2)))
            fig_fc.add_trace(go.Scatter(x=fut_df["Date"], y=fut_df["Forecast"], mode="lines+markers", name="Projected Baseline", line=dict(color=CHART_SEQUENCE[2], width=2.8)))
            fig_fc.add_trace(
                go.Scatter(
                    x=pd.concat([fut_df["Date"], fut_df["Date"][::-1]]),
                    y=pd.concat([fut_df["Upper 95% CI"], fut_df["Lower 95% CI"][::-1]]),
                    fill="toself",
                    fillcolor="rgba(16, 185, 129, 0.18)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="95% Confidence Band",
                )
            )
            st.plotly_chart(style_plotly_figure(fig_fc, height=430, title="Historical Visits, Backtest Validation & Confidence-Interval Projection"), width="stretch")
            render_chart_insight(
                f"Cyan shows actual monthly visits, amber dotted compares out-of-sample holdout predictions (MAE {bt['MAE']:,.1f}), "
                f"and emerald projects the next {horizon} months with shaded 95% uncertainty bands under {fc['regime']}."
            )

            col_a, col_b = st.columns(2)
            with col_a:
                render_data_table(bt_df, title="Holdout Backtest: Actual vs Forecast", key_prefix="fc_bt")
            with col_b:
                render_data_table(fut_df, title="Projected Values & 95% Intervals", download_filename="visit_forecast.csv", key_prefix="fc_fut")
