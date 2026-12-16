"""
Tourist behavioral analytics, repeat-visit decomposition (same vs. different attraction),
and RFM-style engagement segmentation (Recency, Frequency, Mean Rating — no monetary CLV).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def analyze_tourist_behavior(df: pd.DataFrame) -> Dict[str, object]:
    """Build tourist-level engagement metrics, repeat patterns, and behavioral segments."""
    if df.empty:
        empty = pd.DataFrame()
        return {
            "user_profiles": empty,
            "frequency_dist": empty,
            "repeat_breakdown": {},
            "segment_summary": empty,
            "continent_behavior": empty,
        }

    # Reference date = max VisitDate in filtered slice
    dates = pd.to_datetime(df["VisitDate"])
    ref_date = dates.max()

    work = df.copy()
    work["_dt"] = dates

    user_profiles = (
        work.groupby(["UserId", "UserContinent", "UserRegion", "UserCountry"], as_index=False)
        .agg(
            visits=("TransactionId", "count"),
            unique_attractions=("AttractionId", "nunique"),
            unique_categories=("AttractionTypeId", "nunique"),
            unique_modes=("VisitMode", "nunique"),
            avg_rating=("Rating", "mean"),
            min_rating=("Rating", "min"),
            max_rating=("Rating", "max"),
            first_visit=("_dt", "min"),
            last_visit=("_dt", "max"),
            primary_mode=("VisitModeName", lambda s: s.value_counts().index[0]),
        )
    )
    user_profiles["recency_months"] = (
        ((ref_date - user_profiles["last_visit"]).dt.days / 30.4375).round(1)
    )
    user_profiles["avg_rating"] = user_profiles["avg_rating"].round(3)

    # Same-attraction vs different-attraction repeat classification
    user_profiles["has_same_attraction_repeat"] = user_profiles["visits"] > user_profiles["unique_attractions"]
    user_profiles["has_different_attraction_repeat"] = user_profiles["unique_attractions"] >= 2

    def _repeat_type(row: pd.Series) -> str:
        if row["visits"] == 1:
            return "Single-Visit Tourist"
        if row["has_same_attraction_repeat"] and row["has_different_attraction_repeat"]:
            return "Multi-Attraction & Re-Visitor"
        if row["has_different_attraction_repeat"]:
            return "Multi-Attraction Explorer"
        return "Same-Attraction Re-Visitor"

    user_profiles["RepeatType"] = user_profiles.apply(_repeat_type, axis=1)

    # Behavioral Engagement Segments (transparent deterministic rules)
    def _segment(row: pd.Series) -> str:
        if row["avg_rating"] <= 2.5:
            return "At-Risk / Low Satisfaction"
        if row["visits"] >= 4 and row["avg_rating"] >= 4.0:
            return "High-Engagement Advocates"
        if row["visits"] >= 2 and row["avg_rating"] >= 3.5:
            return "Repeat Satisfied Explorers"
        if row["visits"] >= 2:
            return "Repeat Moderate Raters"
        if row["avg_rating"] >= 4.0:
            return "Single-Visit Satisfied"
        return "Single-Visit Neutral"

    user_profiles["EngagementSegment"] = user_profiles.apply(_segment, axis=1)

    # Frequency distribution (1, 2, 3, 4, 5+)
    freq_bucket = user_profiles["visits"].apply(lambda v: f"{v}" if v <= 4 else "5+")
    freq_dist = (
        freq_bucket.value_counts()
        .reindex(["1", "2", "3", "4", "5+"], fill_value=0)
        .reset_index()
    )
    freq_dist.columns = ["Visit Count Bucket", "Tourists"]
    freq_dist["Share %"] = (freq_dist["Tourists"] / max(len(user_profiles), 1) * 100.0).round(2)

    repeat_counts = user_profiles["RepeatType"].value_counts().to_dict()
    total_users = max(len(user_profiles), 1)
    repeat_breakdown = {
        "total_users": int(total_users),
        "single_visit_users": int(repeat_counts.get("Single-Visit Tourist", 0)),
        "repeat_users": int(total_users - repeat_counts.get("Single-Visit Tourist", 0)),
        "same_attraction_only_users": int(repeat_counts.get("Same-Attraction Re-Visitor", 0)),
        "different_attraction_only_users": int(repeat_counts.get("Multi-Attraction Explorer", 0)),
        "both_repeat_users": int(repeat_counts.get("Multi-Attraction & Re-Visitor", 0)),
    }

    segment_summary = (
        user_profiles.groupby("EngagementSegment", as_index=False)
        .agg(
            tourists=("UserId", "count"),
            total_visits=("visits", "sum"),
            avg_visits=("visits", "mean"),
            avg_unique_attractions=("unique_attractions", "mean"),
            avg_rating=("avg_rating", "mean"),
            avg_recency_months=("recency_months", "mean"),
        )
        .sort_values("tourists", ascending=False)
    )
    segment_summary["tourist_share_pct"] = (segment_summary["tourists"] / total_users * 100.0).round(2)
    for c, r in [("avg_visits", 2), ("avg_unique_attractions", 2), ("avg_rating", 3), ("avg_recency_months", 1)]:
        segment_summary[c] = segment_summary[c].round(r)

    continent_behavior = (
        user_profiles.groupby("UserContinent", as_index=False)
        .agg(
            tourists=("UserId", "count"),
            avg_visits=("visits", "mean"),
            repeat_rate_pct=("visits", lambda s: float((s >= 2).mean() * 100.0)),
            avg_rating=("avg_rating", "mean"),
        )
        .sort_values("tourists", ascending=False)
    )
    continent_behavior["avg_visits"] = continent_behavior["avg_visits"].round(2)
    continent_behavior["repeat_rate_pct"] = continent_behavior["repeat_rate_pct"].round(2)
    continent_behavior["avg_rating"] = continent_behavior["avg_rating"].round(3)

    return {
        "user_profiles": user_profiles,
        "frequency_dist": freq_dist,
        "repeat_breakdown": repeat_breakdown,
        "segment_summary": segment_summary,
        "continent_behavior": continent_behavior,
    }
