"""
Attraction, category, and destination performance analytics.
Clearly distinguishes visit frequency (popularity) from average rating (satisfaction),
including Popularity vs. Satisfaction quadrant classification.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def analyze_attractions(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Compute attraction KPIs, popularity-vs-satisfaction quadrants, category & destination tables."""
    if df.empty:
        empty = pd.DataFrame()
        return {"attractions": empty, "categories": empty, "destinations": empty, "top10": empty, "bottom10": empty}

    attr = (
        df.groupby(
            ["AttractionId", "Attraction", "AttractionType", "DestinationCity", "DestinationCountry", "AttractionAddress"],
            as_index=False,
        )
        .agg(
            visits=("TransactionId", "count"),
            unique_tourists=("UserId", "nunique"),
            avg_rating=("Rating", "mean"),
            rating_std=("Rating", "std"),
            satisfaction_pct=("Rating", lambda s: float((s >= 4).mean() * 100.0)),
            low_rating_pct=("Rating", lambda s: float((s <= 2).mean() * 100.0)),
        )
        .sort_values("visits", ascending=False)
    )
    attr["rating_std"] = attr["rating_std"].fillna(0.0).round(3)
    attr["avg_rating"] = attr["avg_rating"].round(3)
    attr["satisfaction_pct"] = attr["satisfaction_pct"].round(2)
    attr["low_rating_pct"] = attr["low_rating_pct"].round(2)
    total_v = max(int(attr["visits"].sum()), 1)
    attr["visit_share_pct"] = (attr["visits"] / total_v * 100.0).round(2)

    # Quadrant analysis using observed medians
    med_visits = float(attr["visits"].median())
    med_rating = float(attr["avg_rating"].median())

    def _quadrant(row: pd.Series) -> str:
        hi_v = row["visits"] >= med_visits
        hi_r = row["avg_rating"] >= med_rating
        if hi_v and hi_r:
            return "Flagship Stars (High Visits, High Rating)"
        if not hi_v and hi_r:
            return "Hidden Gems (Low Visits, High Rating)"
        if hi_v and not hi_r:
            return "Experience Improvement Priority (High Visits, Lower Rating)"
        return "Niche / Repositioning Needed (Low Visits, Lower Rating)"

    attr["Quadrant"] = attr.apply(_quadrant, axis=1)
    attr["median_visits_ref"] = med_visits
    attr["median_rating_ref"] = round(med_rating, 3)

    categories = (
        df.groupby("AttractionType", as_index=False)
        .agg(
            attractions_count=("AttractionId", "nunique"),
            visits=("TransactionId", "count"),
            unique_tourists=("UserId", "nunique"),
            avg_rating=("Rating", "mean"),
            satisfaction_pct=("Rating", lambda s: float((s >= 4).mean() * 100.0)),
            low_rating_pct=("Rating", lambda s: float((s <= 2).mean() * 100.0)),
        )
        .sort_values("visits", ascending=False)
    )
    categories["visit_share_pct"] = (categories["visits"] / max(int(categories["visits"].sum()), 1) * 100.0).round(2)
    categories["avg_rating"] = categories["avg_rating"].round(3)
    categories["satisfaction_pct"] = categories["satisfaction_pct"].round(2)
    categories["low_rating_pct"] = categories["low_rating_pct"].round(2)

    destinations = (
        df.groupby(["DestinationCity", "DestinationProvince", "DestinationCountry"], as_index=False)
        .agg(
            attractions_count=("AttractionId", "nunique"),
            visits=("TransactionId", "count"),
            unique_tourists=("UserId", "nunique"),
            avg_rating=("Rating", "mean"),
            satisfaction_pct=("Rating", lambda s: float((s >= 4).mean() * 100.0)),
            low_rating_pct=("Rating", lambda s: float((s <= 2).mean() * 100.0)),
        )
        .sort_values("visits", ascending=False)
    )
    destinations["visit_share_pct"] = (destinations["visits"] / max(int(destinations["visits"].sum()), 1) * 100.0).round(2)
    destinations["avg_rating"] = destinations["avg_rating"].round(3)
    destinations["satisfaction_pct"] = destinations["satisfaction_pct"].round(2)
    destinations["low_rating_pct"] = destinations["low_rating_pct"].round(2)

    return {
        "attractions": attr,
        "categories": categories,
        "destinations": destinations,
        "top10": attr.head(10).copy(),
        "bottom10": attr.tail(10).sort_values("visits", ascending=True).copy(),
    }
