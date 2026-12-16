"""
Tourism demographics (origin geography) and visit-mode analytics.
Maintains strict separation between tourist origin geography and attraction destination geography.
"""

from __future__ import annotations

from typing import Dict

import pandas as pd


def analyze_demographics(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Analyze tourist origin distributions by continent, region, country, and city."""
    if df.empty:
        empty = pd.DataFrame()
        return {"by_continent": empty, "by_region": empty, "by_country": empty, "by_city": empty, "country_category": empty}

    def _agg(group_cols: list[str]) -> pd.DataFrame:
        res = (
            df.groupby(group_cols, as_index=False)
            .agg(
                visits=("TransactionId", "count"),
                unique_tourists=("UserId", "nunique"),
                avg_rating=("Rating", "mean"),
                satisfaction_pct=("Rating", lambda s: float((s >= 4).mean() * 100.0)),
            )
            .sort_values("visits", ascending=False)
        )
        total_v = max(int(res["visits"].sum()), 1)
        res["visit_share_pct"] = (res["visits"] / total_v * 100.0).round(2)
        res["avg_rating"] = res["avg_rating"].round(3)
        res["satisfaction_pct"] = res["satisfaction_pct"].round(2)
        return res

    by_continent = _agg(["UserContinent"])
    by_region = _agg(["UserContinent", "UserRegion"])
    by_country = _agg(["UserContinent", "UserRegion", "UserCountry"])
    by_city = _agg(["UserCountry", "UserCityEffective"])
    by_city = by_city[by_city["UserCityEffective"] != "Unspecified (Country Verified)"]

    # Top origin countries x attraction category
    top_countries = by_country.head(15)["UserCountry"].tolist()
    country_category = (
        df[df["UserCountry"].isin(top_countries)]
        .groupby(["UserCountry", "AttractionType"], as_index=False)
        .agg(visits=("TransactionId", "count"), avg_rating=("Rating", "mean"))
    )
    country_category["avg_rating"] = country_category["avg_rating"].round(3)

    return {
        "by_continent": by_continent,
        "by_region": by_region,
        "by_country": by_country,
        "by_city": by_city,
        "country_category": country_category,
    }


def analyze_visit_modes(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Analyze visit mode distribution, geographic patterns, category affinity, and trends."""
    if df.empty:
        empty = pd.DataFrame()
        return {
            "summary": empty,
            "by_continent": empty,
            "by_country": empty,
            "by_category": empty,
            "by_attraction": empty,
            "by_year": empty,
            "by_month": empty,
        }

    summary = (
        df.groupby("VisitModeName", as_index=False)
        .agg(
            visits=("TransactionId", "count"),
            unique_tourists=("UserId", "nunique"),
            avg_rating=("Rating", "mean"),
            satisfaction_pct=("Rating", lambda s: float((s >= 4).mean() * 100.0)),
            low_rating_pct=("Rating", lambda s: float((s <= 2).mean() * 100.0)),
        )
        .sort_values("visits", ascending=False)
    )
    total = max(int(summary["visits"].sum()), 1)
    summary["share_pct"] = (summary["visits"] / total * 100.0).round(2)
    summary["avg_rating"] = summary["avg_rating"].round(3)
    summary["satisfaction_pct"] = summary["satisfaction_pct"].round(2)
    summary["low_rating_pct"] = summary["low_rating_pct"].round(2)

    by_continent = (
        df.groupby(["UserContinent", "VisitModeName"], as_index=False)
        .agg(visits=("TransactionId", "count"), avg_rating=("Rating", "mean"))
    )
    by_continent["avg_rating"] = by_continent["avg_rating"].round(3)

    top_countries = df["UserCountry"].value_counts().head(12).index.tolist()
    by_country = (
        df[df["UserCountry"].isin(top_countries)]
        .groupby(["UserCountry", "VisitModeName"], as_index=False)
        .agg(visits=("TransactionId", "count"), avg_rating=("Rating", "mean"))
    )
    by_country["avg_rating"] = by_country["avg_rating"].round(3)

    by_category = (
        df.groupby(["VisitModeName", "AttractionType"], as_index=False)
        .agg(visits=("TransactionId", "count"), avg_rating=("Rating", "mean"))
    )
    mode_totals = by_category.groupby("VisitModeName")["visits"].transform("sum")
    by_category["mode_share_pct"] = (by_category["visits"] / mode_totals.clip(lower=1) * 100.0).round(2)
    by_category["avg_rating"] = by_category["avg_rating"].round(3)

    by_attraction = (
        df.groupby(["VisitModeName", "Attraction"], as_index=False)
        .agg(visits=("TransactionId", "count"), avg_rating=("Rating", "mean"))
    )
    by_attraction["avg_rating"] = by_attraction["avg_rating"].round(3)

    by_year = (
        df.groupby(["VisitYear", "VisitModeName"], as_index=False)
        .agg(visits=("TransactionId", "count"), avg_rating=("Rating", "mean"))
        .sort_values("VisitYear")
    )
    by_year["avg_rating"] = by_year["avg_rating"].round(3)

    by_month = (
        df.groupby(["VisitMonth", "MonthName", "VisitModeName"], as_index=False)
        .agg(visits=("TransactionId", "count"), avg_rating=("Rating", "mean"))
        .sort_values("VisitMonth")
    )
    by_month["avg_rating"] = by_month["avg_rating"].round(3)

    return {
        "summary": summary,
        "by_continent": by_continent,
        "by_country": by_country,
        "by_category": by_category,
        "by_attraction": by_attraction,
        "by_year": by_year,
        "by_month": by_month,
    }
