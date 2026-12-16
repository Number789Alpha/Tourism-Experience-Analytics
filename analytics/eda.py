"""
Core Exploratory Data Analysis (EDA), Executive KPI computation, YoY/MoM comparisons,
and temporal trend analytics.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from config.settings import DEFAULT_KPI_TARGETS


def compute_executive_kpis(
    df: pd.DataFrame,
    targets: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute core executive KPIs, target comparisons, and YoY/MoM deltas."""
    cfg = {**DEFAULT_KPI_TARGETS, **(targets or {})}
    if df.empty:
        return {
            "total_visits": 0,
            "unique_tourists": 0,
            "total_attractions": 0,
            "total_categories": 0,
            "countries_represented": 0,
            "cities_represented": 0,
            "avg_rating": 0.0,
            "satisfaction_rate_pct": 0.0,
            "low_rating_rate_pct": 0.0,
            "avg_visits_per_tourist": 0.0,
            "repeat_visitor_rate_pct": 0.0,
            "most_popular_attraction": "N/A",
            "most_popular_category": "N/A",
            "most_common_visit_mode": "N/A",
            "yoy_visits_pct": None,
            "yoy_rating_delta": None,
            "latest_year": None,
            "prev_year": None,
            "mom_visits_pct": None,
            "latest_ym": None,
            "prev_ym": None,
            "targets": cfg,
        }

    total_visits = int(len(df))
    unique_tourists = int(df["UserId"].nunique())
    user_counts = df.groupby("UserId")["TransactionId"].count()
    repeat_users = int((user_counts >= 2).sum())

    avg_rating = float(df["Rating"].mean())
    sat_rate = float((df["Rating"] >= 4).mean() * 100.0)
    low_rate = float((df["Rating"] <= 2).mean() * 100.0)
    repeat_rate = float(repeat_users / max(unique_tourists, 1) * 100.0)
    avg_visits = float(total_visits / max(unique_tourists, 1))

    pop_attr = df["Attraction"].value_counts().index[0] if not df["Attraction"].empty else "N/A"
    pop_cat = df["AttractionType"].value_counts().index[0] if not df["AttractionType"].empty else "N/A"
    pop_mode = df["VisitModeName"].value_counts().index[0] if not df["VisitModeName"].empty else "N/A"

    # YoY comparison on the two most recent years present in the filtered data
    yearly = df.groupby("VisitYear").agg(visits=("TransactionId", "count"), avg_rating=("Rating", "mean")).sort_index()
    yoy_visits_pct = None
    yoy_rating_delta = None
    latest_year = None
    prev_year = None
    if len(yearly) >= 2:
        latest_year = int(yearly.index[-1])
        prev_year = int(yearly.index[-2])
        prev_v = yearly.loc[prev_year, "visits"]
        curr_v = yearly.loc[latest_year, "visits"]
        yoy_visits_pct = float((curr_v - prev_v) / prev_v * 100.0) if prev_v > 0 else None
        yoy_rating_delta = float(yearly.loc[latest_year, "avg_rating"] - yearly.loc[prev_year, "avg_rating"])

    # MoM comparison on the two most recent VisitYearMonth buckets
    monthly = (
        df.groupby("VisitYearMonth")
        .agg(visits=("TransactionId", "count"), avg_rating=("Rating", "mean"))
        .sort_index()
    )
    mom_visits_pct = None
    latest_ym = None
    prev_ym = None
    if len(monthly) >= 2:
        latest_ym = str(monthly.index[-1])
        prev_ym = str(monthly.index[-2])
        prev_mv = monthly.loc[prev_ym, "visits"]
        curr_mv = monthly.loc[latest_ym, "visits"]
        mom_visits_pct = float((curr_mv - prev_mv) / prev_mv * 100.0) if prev_mv > 0 else None

    return {
        "total_visits": total_visits,
        "unique_tourists": unique_tourists,
        "total_attractions": int(df["AttractionId"].nunique()),
        "total_categories": int(df["AttractionTypeId"].nunique()),
        "countries_represented": int(df["UserCountry"].nunique()),
        "cities_represented": int(df["UserCityEffective"].nunique()),
        "avg_rating": round(avg_rating, 4),
        "satisfaction_rate_pct": round(sat_rate, 2),
        "low_rating_rate_pct": round(low_rate, 2),
        "avg_visits_per_tourist": round(avg_visits, 2),
        "repeat_visitor_rate_pct": round(repeat_rate, 2),
        "most_popular_attraction": str(pop_attr),
        "most_popular_category": str(pop_cat),
        "most_common_visit_mode": str(pop_mode),
        "yoy_visits_pct": round(yoy_visits_pct, 2) if yoy_visits_pct is not None else None,
        "yoy_rating_delta": round(yoy_rating_delta, 3) if yoy_rating_delta is not None else None,
        "latest_year": latest_year,
        "prev_year": prev_year,
        "mom_visits_pct": round(mom_visits_pct, 2) if mom_visits_pct is not None else None,
        "latest_ym": latest_ym,
        "prev_ym": prev_ym,
        "targets": cfg,
        "scorecard_comparisons": [
            {
                "Metric": "Average Rating (1-5)",
                "Actual": round(avg_rating, 3),
                "Target": cfg["target_avg_rating"],
                "Delta": round(avg_rating - cfg["target_avg_rating"], 3),
                "Status": "On Target" if avg_rating >= cfg["target_avg_rating"] else "Below Target",
            },
            {
                "Metric": "Satisfaction Rate (% 4-5★)",
                "Actual": round(sat_rate, 2),
                "Target": cfg["target_satisfaction_rate_pct"],
                "Delta": round(sat_rate - cfg["target_satisfaction_rate_pct"], 2),
                "Status": "On Target" if sat_rate >= cfg["target_satisfaction_rate_pct"] else "Below Target",
            },
            {
                "Metric": "Repeat Visitor Rate (%)",
                "Actual": round(repeat_rate, 2),
                "Target": cfg["target_repeat_visitor_rate_pct"],
                "Delta": round(repeat_rate - cfg["target_repeat_visitor_rate_pct"], 2),
                "Status": "On Target" if repeat_rate >= cfg["target_repeat_visitor_rate_pct"] else "Below Target",
            },
            {
                "Metric": "Low-Rating Alert Rate (% 1-2★)",
                "Actual": round(low_rate, 2),
                "Target": cfg["max_low_rating_rate_pct"],
                "Delta": round(low_rate - cfg["max_low_rating_rate_pct"], 2),
                "Status": "On Target" if low_rate <= cfg["max_low_rating_rate_pct"] else "Above Max Threshold",
            },
        ],
    }


def compute_time_trends(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Compute yearly, monthly seasonality, year-month, and seasonal aggregations."""
    if df.empty:
        empty = pd.DataFrame()
        return {"yearly": empty, "monthly_seasonality": empty, "year_month": empty, "seasonal": empty}

    yearly = (
        df.groupby("VisitYear", as_index=False)
        .agg(
            visits=("TransactionId", "count"),
            unique_tourists=("UserId", "nunique"),
            avg_rating=("Rating", "mean"),
            satisfaction_pct=("Rating", lambda s: float((s >= 4).mean() * 100.0)),
        )
        .sort_values("VisitYear")
    )
    yearly["yoy_visits_pct"] = yearly["visits"].pct_change() * 100.0
    yearly["avg_rating"] = yearly["avg_rating"].round(3)
    yearly["satisfaction_pct"] = yearly["satisfaction_pct"].round(2)
    yearly["yoy_visits_pct"] = yearly["yoy_visits_pct"].round(2)

    monthly_seasonality = (
        df.groupby(["VisitMonth", "MonthName"], as_index=False)
        .agg(
            visits=("TransactionId", "count"),
            unique_tourists=("UserId", "nunique"),
            avg_rating=("Rating", "mean"),
        )
        .sort_values("VisitMonth")
    )
    monthly_seasonality["avg_rating"] = monthly_seasonality["avg_rating"].round(3)

    year_month = (
        df.groupby(["VisitYearMonth", "VisitDate"], as_index=False)
        .agg(
            visits=("TransactionId", "count"),
            unique_tourists=("UserId", "nunique"),
            avg_rating=("Rating", "mean"),
        )
        .sort_values("VisitDate")
    )
    year_month["mom_visits_pct"] = (year_month["visits"].pct_change() * 100.0).round(2)
    year_month["avg_rating"] = year_month["avg_rating"].round(3)

    seasonal = (
        df.groupby("Season", as_index=False)
        .agg(
            visits=("TransactionId", "count"),
            avg_rating=("Rating", "mean"),
            satisfaction_pct=("Rating", lambda s: float((s >= 4).mean() * 100.0)),
        )
        .sort_values("visits", ascending=False)
    )
    seasonal["avg_rating"] = seasonal["avg_rating"].round(3)
    seasonal["satisfaction_pct"] = seasonal["satisfaction_pct"].round(2)

    return {
        "yearly": yearly,
        "monthly_seasonality": monthly_seasonality,
        "year_month": year_month,
        "seasonal": seasonal,
    }


def compute_rating_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return 1-5 rating counts and percentage shares."""
    if df.empty:
        return pd.DataFrame(columns=["Rating", "Visits", "Share %"])
    counts = df["Rating"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
    total = max(int(counts.sum()), 1)
    return pd.DataFrame(
        {
            "Rating": counts.index.astype(int),
            "Visits": counts.values.astype(int),
            "Share %": np.round(counts.values / total * 100.0, 2),
        }
    )
