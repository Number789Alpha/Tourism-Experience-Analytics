"""
Tourism Performance Monitoring, Anomaly Detection, and Time-Series Forecasting.
Evaluates 2013-2022 data suitability, explicitly accounts for the 2020-2022 COVID-19
structural break, performs holdout backtesting, and detects rating/volume anomalies.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from config.settings import DEFAULT_KPI_TARGETS


def detect_monitoring_alerts(
    df: pd.DataFrame,
    thresholds: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Identify destination/attraction performance alerts and monthly anomalies
    using configurable operational thresholds and z-score deviations.
    """
    cfg = {**DEFAULT_KPI_TARGETS, **(thresholds or {})}
    if df.empty:
        return {"alerts": pd.DataFrame(), "monthly_anomalies": pd.DataFrame(), "attraction_scorecard": pd.DataFrame()}

    alerts: List[Dict[str, Any]] = []

    # 1. Attraction-level threshold monitoring
    attr = (
        df.groupby(["AttractionId", "Attraction", "AttractionType", "DestinationCity"], as_index=False)
        .agg(
            visits=("TransactionId", "count"),
            avg_rating=("Rating", "mean"),
            low_rating_pct=("Rating", lambda s: float((s <= 2).mean() * 100.0)),
            sat_pct=("Rating", lambda s: float((s >= 4).mean() * 100.0)),
        )
    )
    overall_mean_rating = float(df["Rating"].mean())
    overall_std_rating = float(attr["avg_rating"].std(ddof=1)) if len(attr) > 1 else 0.25
    attr["rating_z"] = ((attr["avg_rating"] - attr["avg_rating"].mean()) / max(overall_std_rating, 1e-6)).round(2)
    attr["avg_rating"] = attr["avg_rating"].round(3)
    attr["low_rating_pct"] = attr["low_rating_pct"].round(2)
    attr["sat_pct"] = attr["sat_pct"].round(2)

    period_label = f"{int(df['VisitYear'].min())}-{int(df['VisitYear'].max())}"

    for _, row in attr.iterrows():
        if row["low_rating_pct"] > cfg["max_low_rating_rate_pct"]:
            alerts.append(
                {
                    "Severity": "High" if row["low_rating_pct"] > cfg["max_low_rating_rate_pct"] * 1.5 else "Medium",
                    "Alert Type": "High Dissatisfaction Rate",
                    "Entity": row["Attraction"],
                    "Period": period_label,
                    "Observed Metric": f"{row['low_rating_pct']:.2f}% (1-2★) across {int(row['visits']):,} visits",
                    "Threshold": f"<= {cfg['max_low_rating_rate_pct']:.1f}%",
                    "Recommended Check": "Audit recent visitor reviews & on-site service bottlenecks",
                }
            )
        if row["rating_z"] <= cfg["rating_drop_z_threshold"]:
            alerts.append(
                {
                    "Severity": "High",
                    "Alert Type": "Statistical Rating Underperformer",
                    "Entity": row["Attraction"],
                    "Period": period_label,
                    "Observed Metric": f"Avg {row['avg_rating']:.2f}★ (z = {row['rating_z']:.2f} vs portfolio mean {overall_mean_rating:.2f}★)",
                    "Threshold": f"z >= {cfg['rating_drop_z_threshold']}",
                    "Recommended Check": "Compare expectations vs actual experience & facility maintenance",
                }
            )
        if row["visits"] < cfg["min_attraction_visits"]:
            alerts.append(
                {
                    "Severity": "Low",
                    "Alert Type": "Low Visitor Volume",
                    "Entity": row["Attraction"],
                    "Period": period_label,
                    "Observed Metric": f"{int(row['visits']):,} visits (Avg rating {row['avg_rating']:.2f}★)",
                    "Threshold": f">= {int(cfg['min_attraction_visits']):,} visits",
                    "Recommended Check": "Evaluate co-marketing / bundle promotion if rating is strong",
                }
            )

    # 2. Monthly volume & rating anomaly detection (z-score across months in filter)
    monthly = (
        df.groupby(["VisitYearMonth", "VisitDate"], as_index=False)
        .agg(visits=("TransactionId", "count"), avg_rating=("Rating", "mean"))
        .sort_values("VisitDate")
    )
    if len(monthly) >= 6:
        v_mean = monthly["visits"].mean()
        v_std = max(float(monthly["visits"].std(ddof=1)), 1e-6)
        r_mean = monthly["avg_rating"].mean()
        r_std = max(float(monthly["avg_rating"].std(ddof=1)), 1e-6)
        monthly["visits_z"] = ((monthly["visits"] - v_mean) / v_std).round(2)
        monthly["rating_z"] = ((monthly["avg_rating"] - r_mean) / r_std).round(2)
        monthly["avg_rating"] = monthly["avg_rating"].round(3)
        monthly["is_anomaly"] = (
            (monthly["visits_z"].abs() >= cfg["visit_spike_z_threshold"])
            | (monthly["rating_z"] <= cfg["rating_drop_z_threshold"])
        )
        for _, mrow in monthly[monthly["is_anomaly"]].iterrows():
            kind = "Visit Surge/Drop" if abs(mrow["visits_z"]) >= cfg["visit_spike_z_threshold"] else "Monthly Rating Dip"
            alerts.append(
                {
                    "Severity": "Medium",
                    "Alert Type": kind,
                    "Entity": "Overall Portfolio",
                    "Period": mrow["VisitYearMonth"],
                    "Observed Metric": f"{int(mrow['visits']):,} visits (z={mrow['visits_z']:.2f}), Avg {mrow['avg_rating']:.2f}★ (z={mrow['rating_z']:.2f})",
                    "Threshold": f"|visit_z| < {cfg['visit_spike_z_threshold']} & rating_z > {cfg['rating_drop_z_threshold']}",
                    "Recommended Check": "Inspect seasonal campaign, holiday calendar, or pandemic shock",
                }
            )
    else:
        monthly["visits_z"] = 0.0
        monthly["rating_z"] = 0.0
        monthly["is_anomaly"] = False

    alerts_df = pd.DataFrame(alerts)
    if not alerts_df.empty:
        sev_order = {"High": 0, "Medium": 1, "Low": 2}
        alerts_df["_ord"] = alerts_df["Severity"].map(sev_order).fillna(3)
        alerts_df = alerts_df.sort_values(["_ord", "Alert Type"]).drop(columns=["_ord"]).reset_index(drop=True)

    return {
        "alerts": alerts_df,
        "monthly_anomalies": monthly,
        "attraction_scorecard": attr.sort_values("visits", ascending=False).reset_index(drop=True),
    }


def evaluate_and_forecast_visits(
    df: pd.DataFrame,
    horizon_months: int = 12,
    exclude_covid_for_baseline: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate historical monthly time series suitability and produce backtested forecasts
    with confidence intervals and explicit COVID-19 structural break warnings.
    """
    if df.empty:
        return {"suitable": False, "reason": "No visit data in current filter selection."}

    monthly = (
        df.groupby("VisitDate", as_index=False)
        .agg(visits=("TransactionId", "count"), avg_rating=("Rating", "mean"))
        .sort_values("VisitDate")
    )
    monthly["ds"] = pd.to_datetime(monthly["VisitDate"])
    full_idx = pd.date_range(monthly["ds"].min(), monthly["ds"].max(), freq="MS")
    ts = (
        monthly.set_index("ds")["visits"]
        .reindex(full_idx, fill_value=0)
        .astype(float)
    )

    covid_mask = ts.index.year >= 2020
    pre_covid_ts = ts[~covid_mask]
    has_covid_break = bool(covid_mask.any()) and (
        pre_covid_ts.mean() > 0 and ts[covid_mask].mean() < pre_covid_ts.mean() * 0.25
    )

    suitability_notes: List[str] = []
    if has_covid_break:
        suitability_notes.append(
            f"Severe structural break detected in 2020-2022 (mean {ts[covid_mask].mean():.1f} visits/mo vs {pre_covid_ts.mean():.1f} pre-2020)."
        )
    if len(ts) < 24:
        return {
            "suitable": False,
            "reason": f"Only {len(ts)} monthly periods available; at least 24 months are required for seasonal forecasting.",
            "history": ts.reset_index().rename(columns={"index": "ds", "visits": "actual"}),
        }

    # Choose modeling series: pre-COVID structural baseline when requested & available (>=36 mos)
    model_series = pre_covid_ts if (exclude_covid_for_baseline and len(pre_covid_ts) >= 36) else ts
    regime_label = (
        "Pre-COVID Structural Baseline (2013-2019)"
        if (exclude_covid_for_baseline and len(pre_covid_ts) >= 36)
        else "Full Series (Including 2020-2022 Shock)"
    )

    # Holdout backtest on last min(12, len//4) months of model_series
    test_len = min(12, max(len(model_series) // 5, 3))
    train_s = model_series.iloc[:-test_len]
    test_s = model_series.iloc[-test_len:]

    def _fit_forecast(series: pd.Series, steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        try:
            if len(series) >= 24:
                fit = ExponentialSmoothing(
                    series,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=12,
                    initialization_method="estimated",
                ).fit(optimized=True)
                method = "Holt-Winters Additive Seasonal (period=12)"
            else:
                fit = ExponentialSmoothing(
                    series,
                    trend="add",
                    seasonal=None,
                    initialization_method="estimated",
                ).fit(optimized=True)
                method = "Holt Linear Trend"
            pred = np.maximum(fit.forecast(steps).to_numpy(), 0.0)
            resid_std = float(np.std(series.to_numpy() - fit.fittedvalues.to_numpy(), ddof=1))
        except Exception:
            # Seasonal naive fallback
            if len(series) >= 12:
                last_season = series.iloc[-12:].to_numpy()
                pred = np.tile(last_season, int(np.ceil(steps / 12)))[:steps]
            else:
                pred = np.full(steps, float(series.mean()))
            resid_std = float(series.std(ddof=1)) if len(series) > 1 else 10.0
            method = "Seasonal Naive Fallback"

        # Expand uncertainty slightly with horizon step sqrt(h)
        h_scale = np.sqrt(np.arange(1, steps + 1))
        margin = 1.96 * resid_std * (0.65 + 0.35 * (h_scale / max(h_scale[0], 1.0)))
        lower = np.maximum(pred - margin, 0.0)
        upper = pred + margin
        return pred, lower, upper, method

    bt_pred, bt_lo, bt_hi, method_name = _fit_forecast(train_s, test_len)
    actual_bt = test_s.to_numpy()
    mae = float(np.mean(np.abs(actual_bt - bt_pred)))
    rmse = float(np.sqrt(np.mean((actual_bt - bt_pred) ** 2)))
    non_zero = actual_bt > 0
    mape = float(np.mean(np.abs((actual_bt[non_zero] - bt_pred[non_zero]) / actual_bt[non_zero])) * 100.0) if non_zero.any() else None

    bt_df = pd.DataFrame(
        {
            "Date": test_s.index,
            "Actual": np.round(actual_bt, 1),
            "Forecast": np.round(bt_pred, 1),
            "Lower 95% CI": np.round(bt_lo, 1),
            "Upper 95% CI": np.round(bt_hi, 1),
        }
    )

    # Future projection from the chosen model_series
    fut_pred, fut_lo, fut_hi, _ = _fit_forecast(model_series, horizon_months)
    fut_idx = pd.date_range(model_series.index[-1] + pd.offsets.MonthBegin(1), periods=horizon_months, freq="MS")
    fut_df = pd.DataFrame(
        {
            "Date": fut_idx,
            "Forecast": np.round(fut_pred, 1),
            "Lower 95% CI": np.round(fut_lo, 1),
            "Upper 95% CI": np.round(fut_hi, 1),
        }
    )

    reliability = "Moderate (Pre-COVID Baseline Only)" if exclude_covid_for_baseline and has_covid_break else "Low (Pandemic Structural Break Present)"
    if mape is not None and mape > 50:
        reliability = "Low (High Backtest Error — Treat as Exploratory Trend Only)"

    return {
        "suitable": True,
        "regime": regime_label,
        "method": method_name,
        "reliability": reliability,
        "has_covid_break": has_covid_break,
        "suitability_notes": suitability_notes,
        "backtest_metrics": {
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "MAPE %": round(mape, 2) if mape is not None else None,
            "Holdout Months": int(test_len),
        },
        "history": ts.reset_index().rename(columns={"index": "Date", "visits": "Actual"}),
        "backtest": bt_df,
        "forecast": fut_df,
    }
