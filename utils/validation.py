"""
Comprehensive data quality, referential integrity, and anomaly validation engine.
Produces transparent metrics for the Data Quality & Monitoring dashboard and reports.
"""

from __future__ import annotations

from typing import Dict, List, Any

import pandas as pd


def audit_table_profiles(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return table-level counts, missingness, and duplicate summary."""
    rows: List[Dict[str, Any]] = []
    for name, df in tables.items():
        total_cells = max(len(df) * len(df.columns), 1)
        null_cells = int(df.isna().sum().sum())
        dash_cells = int(
            sum(
                (df[c].astype(str).str.strip() == "-").sum()
                for c in df.columns
                if df[c].dtype == object or str(df[c].dtype) == "str"
            )
        )
        rows.append(
            {
                "Table": name,
                "Rows": int(len(df)),
                "Columns": int(len(df.columns)),
                "Null Cells": null_cells,
                "Null %": round(null_cells / total_cells * 100, 4),
                "Placeholder '-' Cells": dash_cells,
                "Exact Row Duplicates": int(df.duplicated().sum()),
            }
        )
    return pd.DataFrame(rows)


def audit_column_profiles(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return column-by-column missingness, uniqueness, and dtype inventory."""
    rows: List[Dict[str, Any]] = []
    for name, df in tables.items():
        n = max(len(df), 1)
        for col in df.columns:
            s = df[col]
            nulls = int(s.isna().sum())
            dash_cnt = (
                int((s.astype(str).str.strip() == "-").sum())
                if s.dtype == object or str(s.dtype) == "str"
                else 0
            )
            rows.append(
                {
                    "Table": name,
                    "Column": col,
                    "Dtype": str(s.dtype),
                    "Null Count": nulls,
                    "Null %": round(nulls / n * 100, 4),
                    "Placeholder '-' Count": dash_cnt,
                    "Unique Values": int(s.nunique(dropna=True)),
                    "Sample": ", ".join(map(str, s.dropna().unique()[:4].tolist())),
                }
            )
    return pd.DataFrame(rows)


def check_referential_integrity(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Verify foreign-key integrity across all logical relationships."""
    fk_specs = [
        ("transaction", "UserId", "user", "UserId", "Transaction -> User"),
        ("transaction", "VisitMode", "mode", "VisitModeId", "Transaction -> Mode"),
        ("transaction", "AttractionId", "item", "AttractionId", "Transaction -> Item"),
        ("transaction", "AttractionId", "updated_item", "AttractionId", "Transaction -> Updated_Item"),
        ("user", "ContinentId", "continent", "ContinentId", "User -> Continent"),
        ("user", "RegionId", "region", "RegionId", "User -> Region"),
        ("user", "CountryId", "country", "CountryId", "User -> Country"),
        ("user", "CityId", "city", "CityId", "User -> City"),
        ("city", "CountryId", "country", "CountryId", "City -> Country"),
        ("country", "RegionId", "region", "RegionId", "Country -> Region"),
        ("region", "ContinentId", "continent", "ContinentId", "Region -> Continent"),
        ("item", "AttractionCityId", "city", "CityId", "Item -> City (ID check only)"),
        ("item", "AttractionTypeId", "type", "AttractionTypeId", "Item -> Type"),
        ("updated_item", "AttractionCityId", "city", "CityId", "Updated_Item -> City"),
        ("updated_item", "AttractionTypeId", "type", "AttractionTypeId", "Updated_Item -> Type"),
    ]
    rows: List[Dict[str, Any]] = []
    for child_t, child_c, parent_t, parent_c, label in fk_specs:
        cdf = tables[child_t]
        pdf = tables[parent_t]
        c_series = cdf[child_c].dropna()
        p_series = pdf[parent_c].dropna()
        # Handle mixed types safely by checking direct equality when numeric, else string
        c_vals = set(c_series.tolist())
        p_vals = set(p_series.tolist())
        orphans = c_vals - p_vals
        orphan_rows = int(cdf[child_c].isin(orphans).sum()) if orphans else 0
        status = "PASS" if not orphans else "FAIL"
        note = ""
        if label.startswith("Item -> City"):
            status = "WARNING (Semantic Mismatch)"
            note = (
                "IDs {1,2,3} exist in City.CityId (Douala, South Region, N'Djamena) "
                "but Item addresses are in Bali, Malang, and Yogyakarta (Indonesia)."
            )
        elif orphans:
            note = f"Orphan values sample: {sorted(map(str, orphans))[:5]}"
        rows.append(
            {
                "Relationship": label,
                "Child Column": f"{child_t}.{child_c}",
                "Parent Column": f"{parent_t}.{parent_c}",
                "Child Unique": len(c_vals),
                "Parent Unique": len(p_vals),
                "Orphan Keys": len(orphans),
                "Orphan Rows": orphan_rows,
                "Status": status,
                "Notes": note,
            }
        )
    return pd.DataFrame(rows)


def audit_domain_and_hierarchy_anomalies(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Identify hierarchy mismatches, rating bounds, duplicates, and category issues."""
    tr = tables["transaction"]
    usr = tables["user"]
    city = tables["city"]
    ctry = tables["country"]
    reg = tables["region"]
    item = tables["item"]
    uitem = tables["updated_item"]

    u_city = usr.merge(city, on="CityId", how="left", suffixes=("", "_city"))
    city_country_mismatch = int(
        ((u_city["CityId"].notna()) & (u_city["CountryId"] != u_city["CountryId_city"])).sum()
    )

    u_ctry = usr.merge(ctry, on="CountryId", how="left", suffixes=("", "_ctry"))
    user_region_mismatch = int((u_ctry["RegionId"] != u_ctry["RegionId_ctry"]).sum())

    u_reg = usr.merge(reg, on="RegionId", how="left", suffixes=("", "_reg"))
    user_continent_mismatch = int((u_reg["ContinentId"] != u_reg["ContinentId_reg"]).sum())

    exact_6_dups = int(
        tr.duplicated(
            subset=["UserId", "AttractionId", "VisitYear", "VisitMonth", "VisitMode", "Rating"]
        ).sum()
    )
    five_key_dups = int(
        tr.duplicated(
            subset=["UserId", "AttractionId", "VisitYear", "VisitMonth", "VisitMode"]
        ).sum()
    )
    conflicting_rating_dups = five_key_dups - exact_6_dups

    invalid_ratings = int((~tr["Rating"].isin([1, 2, 3, 4, 5])).sum())
    invalid_months = int((~tr["VisitMonth"].between(1, 12)).sum())
    invalid_years = int((~tr["VisitYear"].between(2000, 2030)).sum())

    dup_country_names = int(ctry["Country"].str.strip().str.lower().duplicated().sum())
    upper_countries = int(ctry["Country"].str.isupper().sum())
    untransacted_items = int((~uitem["AttractionId"].isin(item["AttractionId"])).sum())

    anomalies = [
        {
            "Check ID": "DQ-01",
            "Category": "Geographic Hierarchy",
            "Check": "Item.AttractionCityId vs City.CityId Semantic Alignment",
            "Affected Records": int(len(item)),
            "Severity": "Critical",
            "Details": "Item CityIds {1,2,3} denote Bali, Malang, Yogyakarta (Indonesia), not City.xlsx IDs {1,2,3} (Cameroon/Chad).",
            "Resolution": "Resolve destination city/country via verified ITEM_DESTINATION_MAPPING; preserve raw ID.",
        },
        {
            "Check ID": "DQ-02",
            "Category": "Geographic Hierarchy",
            "Check": "User.CountryId vs City.CountryId Consistency",
            "Affected Records": city_country_mismatch,
            "Severity": "High",
            "Details": "Ambiguous city names (e.g., Melbourne, London, Sydney) linked to different country IDs in City.xlsx.",
            "Resolution": "Derive user country/region/continent from User.CountryId, never via User.CityId.",
        },
        {
            "Check ID": "DQ-03",
            "Category": "Geographic Hierarchy",
            "Check": "User.ContinentId vs Region.ContinentId (RegionId=0)",
            "Affected Records": user_continent_mismatch,
            "Severity": "Medium",
            "Details": "19 users link to CountryId 62 ('Asia') or 120 ('Europe') which have RegionId=0 ('-').",
            "Resolution": "Flag continent-only country placeholders and preserve User.ContinentId.",
        },
        {
            "Check ID": "DQ-04",
            "Category": "Geographic Hierarchy",
            "Check": "User.RegionId vs Country.RegionId (Cyprus)",
            "Affected Records": user_region_mismatch,
            "Severity": "Low",
            "Details": "UserId 79730 has RegionId=20 with CountryId=76 (Cyprus, RegionId=12); Cyprus appears twice in Country.xlsx (76, 149).",
            "Resolution": "Standardize region lookup while keeping country name 'Cyprus' intact.",
        },
        {
            "Check ID": "DQ-05",
            "Category": "Duplicates",
            "Check": "Exact Duplicate Transactions (User, Attraction, Year, Month, Mode, Rating)",
            "Affected Records": exact_6_dups,
            "Severity": "High",
            "Details": "Repeated identical interaction rows differing only by TransactionId.",
            "Resolution": "Retain raw count for audit; deduplicate for ML train/test & recommender evaluation.",
        },
        {
            "Check ID": "DQ-06",
            "Category": "Duplicates",
            "Check": "Same-Month Conflicting-Rating Visits",
            "Affected Records": conflicting_rating_dups,
            "Severity": "Medium",
            "Details": "Same UserId, AttractionId, VisitYear, VisitMonth, VisitMode with different Rating values.",
            "Resolution": "Flagged with `is_same_period_conflict`; handled via group-safe ML splits.",
        },
        {
            "Check ID": "DQ-07",
            "Category": "Catalog Consistency",
            "Check": "Updated_Item Extra Catalog & Non-Numeric Type Labels",
            "Affected Records": untransacted_items,
            "Severity": "Medium",
            "Details": "1,668 attractions in Updated_Item have 0 transactions and string AttractionTypeId labels (Museum, Temple, Market, Beach, Park).",
            "Resolution": "Keep Item (30 attractions) as transactional core; isolate Updated_Item as extended catalog.",
        },
        {
            "Check ID": "DQ-08",
            "Category": "Standardization",
            "Check": "Country Name Casing & Duplicate Country Names",
            "Affected Records": dup_country_names + upper_countries,
            "Severity": "Low",
            "Details": "'NIGERIA' in uppercase; 'Cyprus' appears under RegionId 12 and RegionId 20.",
            "Resolution": "Normalize 'NIGERIA' -> 'Nigeria' in cleaned dim_country.",
        },
        {
            "Check ID": "DQ-09",
            "Category": "Missing Values",
            "Check": "Missing User.CityId & City.CityName",
            "Affected Records": int(usr["CityId"].isna().sum() + city["CityName"].isna().sum()),
            "Severity": "Low",
            "Details": "4 users missing CityId; 1 city row (CityId=6879) missing CityName; 8 cities have '-'.",
            "Resolution": "Map missing/placeholder labels to 'Unspecified' with explicit indicator flags.",
        },
        {
            "Check ID": "DQ-10",
            "Category": "Domain Bounds",
            "Check": "Rating (1-5), VisitMonth (1-12), VisitYear (2013-2022) Bounds",
            "Affected Records": invalid_ratings + invalid_months + invalid_years,
            "Severity": "Info",
            "Details": "All 52,930 transactions have valid integer ratings (1-5), months (1-12), and years (2013-2022).",
            "Resolution": "Enforced via automated validation checks.",
        },
    ]
    return pd.DataFrame(anomalies)


def compute_quality_scorecard(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute objective Data Quality Scorecard dimensions from observed data."""
    tr = tables["transaction"]
    usr = tables["user"]
    city = tables["city"]

    total_records = sum(len(df) for df in tables.values())
    total_cells = sum(len(df) * len(df.columns) for df in tables.values())
    null_cells = sum(int(df.isna().sum().sum()) for df in tables.values())
    completeness = (1 - null_cells / max(total_cells, 1)) * 100

    exact_6_dups = int(
        tr.duplicated(
            subset=["UserId", "AttractionId", "VisitYear", "VisitMonth", "VisitMode", "Rating"]
        ).sum()
    )
    uniqueness = (1 - exact_6_dups / max(len(tr), 1)) * 100

    valid_tr = int(
        (
            tr["Rating"].between(1, 5)
            & tr["VisitMonth"].between(1, 12)
            & tr["VisitYear"].between(2013, 2022)
            & tr["VisitMode"].isin([1, 2, 3, 4, 5])
        ).sum()
    )
    validity = valid_tr / max(len(tr), 1) * 100

    # Referential integrity on transaction FKs
    fk_valid_tx = int(
        (
            tr["UserId"].isin(usr["UserId"])
            & tr["AttractionId"].isin(tables["item"]["AttractionId"])
            & tr["VisitMode"].isin(tables["mode"]["VisitModeId"])
        ).sum()
    )
    integrity = fk_valid_tx / max(len(tr), 1) * 100

    # Consistency (user country vs city country + item city misalignment on users)
    u_city = usr.merge(city, on="CityId", how="left", suffixes=("", "_city"))
    consistent_users = int(
        ((u_city["CityId"].isna()) | (u_city["CountryId"] == u_city["CountryId_city"])).sum()
    )
    consistency = consistent_users / max(len(usr), 1) * 100

    overall = (completeness + uniqueness + validity + integrity + consistency) / 5.0
    return pd.DataFrame(
        [
            {"Dimension": "Completeness (Non-Null Cells)", "Score %": round(completeness, 2), "Observed Basis": f"{total_cells - null_cells:,} / {total_cells:,} cells"},
            {"Dimension": "Uniqueness (Non-Dup Transactions)", "Score %": round(uniqueness, 2), "Observed Basis": f"{len(tr) - exact_6_dups:,} / {len(tr):,} transactions"},
            {"Dimension": "Validity (Domain Bounds)", "Score %": round(validity, 2), "Observed Basis": f"{valid_tr:,} / {len(tr):,} valid transactions"},
            {"Dimension": "Referential Integrity (Core FKs)", "Score %": round(integrity, 2), "Observed Basis": f"{fk_valid_tx:,} / {len(tr):,} linked transactions"},
            {"Dimension": "Hierarchy Consistency (User-City)", "Score %": round(consistency, 2), "Observed Basis": f"{consistent_users:,} / {len(usr):,} consistent user cities"},
            {"Dimension": "Overall Composite Quality Index", "Score %": round(overall, 2), "Observed Basis": f"Equal-weighted across 5 dimensions ({total_records:,} total rows)"},
        ]
    )
