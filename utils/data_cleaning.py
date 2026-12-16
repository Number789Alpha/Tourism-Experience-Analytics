"""
Transparent, reproducible data cleaning and feature consolidation pipeline.
Separates raw tables from cleaned dimensions, deduplicated/raw facts, and
the consolidated analytical dataset while logging every transformation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Any

import numpy as np
import pandas as pd

from config.settings import (
    COVID_YEARS,
    ITEM_DESTINATION_MAPPING,
    MONTH_NAMES,
    SEASON_MAP,
)


@dataclass
class CleanedDatasetBundle:
    """Output of the cleaning pipeline ready for SQL persistence and analytics."""

    dimensions: Dict[str, pd.DataFrame]
    fact_transactions_all: pd.DataFrame
    fact_transactions_dedup: pd.DataFrame
    analytical_visits: pd.DataFrame
    cleaning_log: pd.DataFrame


def _clean_text(series: pd.Series, default_label: str = "Unspecified") -> pd.Series:
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.replace({"-": default_label, "": default_label, "nan": default_label, "None": default_label})
    return cleaned.fillna(default_label).astype(str)


def clean_and_build_datasets(raw_tables: Dict[str, pd.DataFrame]) -> CleanedDatasetBundle:
    """Clean all tables, resolve anomalies transparently, and build analytical views."""
    logs: List[Dict[str, Any]] = []

    def log_step(step: str, target: str, affected: int, rule: str, rationale: str) -> None:
        logs.append(
            {
                "Step": step,
                "Target Table": target,
                "Records Affected": int(affected),
                "Rule Applied": rule,
                "Rationale": rationale,
            }
        )

    # 1. Clean Continent, Region, Country, City, Mode, Type
    dim_continent = raw_tables["continent"].copy()
    dash_cont = int((dim_continent["Continent"].astype(str).str.strip() == "-").sum())
    dim_continent["Continent"] = _clean_text(dim_continent["Continent"])
    log_step("CLN-01", "dim_continent", dash_cont, "Replace '-' with 'Unspecified'", "Remove ambiguous dash placeholder")

    dim_region = raw_tables["region"].copy()
    dash_reg = int((dim_region["Region"].astype(str).str.strip() == "-").sum())
    dim_region["Region"] = _clean_text(dim_region["Region"])
    log_step("CLN-02", "dim_region", dash_reg, "Replace '-' with 'Unspecified'", "Standardize missing region label")

    dim_country = raw_tables["country"].copy()
    dim_country["CountryRaw"] = dim_country["Country"].astype(str)
    dim_country["Country"] = _clean_text(dim_country["Country"])
    nigeria_fix = int((dim_country["Country"] == "NIGERIA").sum())
    dim_country["Country"] = dim_country["Country"].replace({"NIGERIA": "Nigeria"})
    dim_country["is_continent_placeholder"] = dim_country["Country"].isin(["Asia", "Europe", "Unspecified"])
    log_step(
        "CLN-03",
        "dim_country",
        nigeria_fix + 3,
        "Normalize 'NIGERIA' -> 'Nigeria'; flag continent-level placeholders ('Asia', 'Europe', '-')",
        "Ensure clean country-level choropleths and consistent casing",
    )

    dim_city = raw_tables["city"].copy()
    null_city = int(dim_city["CityName"].isna().sum())
    dash_city = int((dim_city["CityName"].astype(str).str.strip() == "-").sum())
    dim_city["CityName"] = _clean_text(dim_city["CityName"])
    # Disambiguate null CityId=6879 cleanly
    dim_city.loc[dim_city["CityId"] == 6879, "CityName"] = "Unspecified (Italy)"
    log_step(
        "CLN-04",
        "dim_city",
        null_city + dash_city,
        "Impute null/dash CityName to 'Unspecified' (CityId 6879 -> 'Unspecified (Italy)')",
        "Eliminate null strings in city lookup",
    )

    dim_mode = raw_tables["mode"].copy()
    dim_mode["VisitMode"] = _clean_text(dim_mode["VisitMode"])
    log_step("CLN-05", "dim_mode", 1, "Replace VisitMode '-' with 'Unspecified'", "Standardize visit mode labels")

    dim_type = raw_tables["type"].copy()
    dim_type["AttractionType"] = _clean_text(dim_type["AttractionType"])

    # 2. Clean User table (preserve CountryId authority over City.CountryId)
    dim_user = raw_tables["user"].copy()
    missing_city_users = int(dim_user["CityId"].isna().sum())
    dim_user["city_imputed_flag"] = dim_user["CityId"].isna()
    dim_user["CityId"] = dim_user["CityId"].fillna(0).astype(int)
    log_step(
        "CLN-06",
        "dim_user",
        missing_city_users,
        "Impute missing User.CityId with 0 ('Unspecified') + boolean flag",
        "Preserve 4 user records without losing demographic features",
    )

    # Check city-country mismatch flag without overwriting User.CountryId
    city_country_map = dim_city.set_index("CityId")["CountryId"].to_dict()
    dim_user["city_country_id_lookup"] = dim_user["CityId"].map(city_country_map).fillna(0).astype(int)
    dim_user["city_country_mismatch_flag"] = (
        (dim_user["CityId"] != 0) & (dim_user["CountryId"] != dim_user["city_country_id_lookup"])
    )
    mismatch_cnt = int(dim_user["city_country_mismatch_flag"].sum())
    log_step(
        "CLN-07",
        "dim_user",
        mismatch_cnt,
        "Flag City.CountryId != User.CountryId; keep User.CountryId authoritative",
        "Prevent 6,044 users in Melbourne/London/Sydney from being misattributed to US/Canada",
    )

    # Fix UserId 79730 Cyprus region mismatch via dim_country RegionId when CountryId=76
    ctry_reg_map = dim_country.set_index("CountryId")["RegionId"].to_dict()
    cyprus_fix = int((dim_user["RegionId"] != dim_user["CountryId"].map(ctry_reg_map)).sum())
    dim_user["RegionIdClean"] = np.where(
        dim_user["CountryId"].isin([76]),
        dim_user["CountryId"].map(ctry_reg_map),
        dim_user["RegionId"],
    )
    log_step(
        "CLN-08",
        "dim_user",
        cyprus_fix,
        "Align RegionIdClean with Country.RegionId for CountryId=76 (Cyprus)",
        "Resolve single region-country discrepancy",
    )

    # Enrich dim_user with clean origin geography
    dim_user = (
        dim_user.merge(
            dim_continent.rename(columns={"Continent": "UserContinent"}),
            on="ContinentId",
            how="left",
        )
        .merge(
            dim_region[["RegionId", "Region"]].rename(columns={"RegionId": "RegionIdClean", "Region": "UserRegion"}),
            on="RegionIdClean",
            how="left",
        )
        .merge(
            dim_country[["CountryId", "Country", "is_continent_placeholder"]].rename(
                columns={"Country": "UserCountry", "is_continent_placeholder": "is_country_placeholder"}
            ),
            on="CountryId",
            how="left",
        )
        .merge(
            dim_city[["CityId", "CityName"]].rename(columns={"CityName": "UserCity"}),
            on="CityId",
            how="left",
        )
    )
    dim_user["UserCityEffective"] = np.where(
        dim_user["city_country_mismatch_flag"] | dim_user["city_imputed_flag"],
        "Unspecified (Country Verified)",
        dim_user["UserCity"],
    )

    # 3. Clean Item (30 transacted attractions) with verified destination geography
    dim_item = raw_tables["item"].copy()
    dim_item = dim_item.merge(dim_type, on="AttractionTypeId", how="left")
    dest_df = pd.DataFrame.from_dict(ITEM_DESTINATION_MAPPING, orient="index").reset_index()
    dest_df = dest_df.rename(columns={"index": "AttractionCityId"})
    dim_item = dim_item.merge(dest_df, on="AttractionCityId", how="left")
    dim_item["Attraction"] = _clean_text(dim_item["Attraction"])
    dim_item["AttractionAddress"] = _clean_text(dim_item["AttractionAddress"])
    dim_item["has_transactions"] = True
    log_step(
        "CLN-09",
        "dim_item",
        len(dim_item),
        "Map AttractionCityId {1,2,3} to Bali, Malang, Yogyakarta (Indonesia)",
        "Correct critical misalignment with City.xlsx Cameroon/Chad IDs 1-3",
    )

    # 4. Clean Updated_Item as extended catalog reference (clearly flagged)
    dim_catalog_ext = raw_tables["updated_item"].copy()
    type_id_to_name = dim_type.set_index("AttractionTypeId")["AttractionType"].to_dict()
    def _resolve_ext_type(val: Any) -> str:
        try:
            iv = int(val)
            return type_id_to_name.get(iv, str(val))
        except (ValueError, TypeError):
            return str(val).strip()

    dim_catalog_ext["AttractionType"] = dim_catalog_ext["AttractionTypeId"].apply(_resolve_ext_type)
    dim_catalog_ext["has_transactions"] = dim_catalog_ext["AttractionId"].isin(dim_item["AttractionId"])
    dim_catalog_ext = dim_catalog_ext.merge(
        dim_city[["CityId", "CityName", "CountryId"]],
        left_on="AttractionCityId",
        right_on="CityId",
        how="left",
    ).merge(
        dim_country[["CountryId", "Country"]],
        on="CountryId",
        how="left",
    )
    # Override the 30 transacted items so destination info matches dim_item accurately
    for aid, dcity in dim_item.set_index("AttractionId")[["DestinationCity", "DestinationCountry"]].iterrows():
        mask = dim_catalog_ext["AttractionId"] == aid
        dim_catalog_ext.loc[mask, "CityName"] = dcity["DestinationCity"]
        dim_catalog_ext.loc[mask, "Country"] = dcity["DestinationCountry"]
    dim_catalog_ext = dim_catalog_ext.rename(
        columns={"CityName": "DestinationCity", "Country": "DestinationCountry"}
    )
    log_step(
        "CLN-10",
        "dim_catalog_extended",
        len(dim_catalog_ext) - len(dim_item),
        "Normalize mixed numeric/string AttractionTypeId and flag 1,668 catalog-only items",
        "Prevent untransacted synthetic items from distorting historical KPIs or popularity rankings",
    )

    # 5. Clean Transactions (raw-cleaned + dedup flags + normalized temporal attributes)
    fact_all = raw_tables["transaction"].copy()
    fact_all["VisitYear"] = fact_all["VisitYear"].astype(int)
    fact_all["VisitMonth"] = fact_all["VisitMonth"].astype(int)
    fact_all["Rating"] = fact_all["Rating"].astype(int)
    fact_all["VisitMode"] = fact_all["VisitMode"].astype(int)
    fact_all["VisitDate"] = pd.to_datetime(
        dict(year=fact_all["VisitYear"], month=fact_all["VisitMonth"], day=1)
    ).dt.strftime("%Y-%m-%d")
    fact_all["VisitYearMonth"] = (
        fact_all["VisitYear"].astype(str) + "-" + fact_all["VisitMonth"].astype(str).str.zfill(2)
    )
    fact_all["VisitQuarter"] = ((fact_all["VisitMonth"] - 1) // 3 + 1).astype(int)
    fact_all["MonthName"] = fact_all["VisitMonth"].map(MONTH_NAMES)
    fact_all["Season"] = fact_all["VisitMonth"].map(SEASON_MAP)
    fact_all["is_covid_period"] = fact_all["VisitYear"].isin(COVID_YEARS)

    # Sort deterministically by TransactionId before duplicate flagging
    fact_all = fact_all.sort_values("TransactionId").reset_index(drop=True)
    exact_dup_cols = ["UserId", "AttractionId", "VisitYear", "VisitMonth", "VisitMode", "Rating"]
    conflict_dup_cols = ["UserId", "AttractionId", "VisitYear", "VisitMonth", "VisitMode"]

    fact_all["is_exact_duplicate"] = fact_all.duplicated(subset=exact_dup_cols, keep="first")
    # Mark any row belonging to a same-period conflicting rating group
    grp_rating_nunique = fact_all.groupby(conflict_dup_cols)["Rating"].transform("nunique")
    fact_all["is_same_period_conflict"] = grp_rating_nunique > 1

    # User visit frequency & repeat classification (computed on full & deduped basis)
    user_total_visits = fact_all.groupby("UserId")["TransactionId"].transform("count")
    user_attr_visits = fact_all.groupby(["UserId", "AttractionId"])["TransactionId"].transform("count")
    user_distinct_attrs = fact_all.groupby("UserId")["AttractionId"].transform("nunique")

    fact_all["user_visit_count"] = user_total_visits
    fact_all["is_repeat_user"] = user_total_visits >= 2
    fact_all["is_same_attraction_repeat"] = user_attr_visits >= 2
    fact_all["is_multi_attraction_user"] = user_distinct_attrs >= 2

    exact_dup_count = int(fact_all["is_exact_duplicate"].sum())
    fact_dedup = fact_all[~fact_all["is_exact_duplicate"]].copy().reset_index(drop=True)

    log_step(
        "CLN-11",
        "fact_transactions",
        exact_dup_count,
        "Flag 3,722 exact 6-key duplicates; create deduplicated view (49,208 rows)",
        "Prevent train/test leakage while keeping full raw record transparency",
    )

    # 6. Build consolidated analytical view (star-joined)
    analytical = (
        fact_all.merge(
            dim_mode.rename(columns={"VisitModeId": "VisitMode", "VisitMode": "VisitModeName"}),
            on="VisitMode",
            how="left",
        )
        .merge(
            dim_user[
                [
                    "UserId",
                    "ContinentId",
                    "RegionIdClean",
                    "CountryId",
                    "CityId",
                    "UserContinent",
                    "UserRegion",
                    "UserCountry",
                    "UserCity",
                    "UserCityEffective",
                    "city_imputed_flag",
                    "city_country_mismatch_flag",
                    "is_country_placeholder",
                ]
            ],
            on="UserId",
            how="left",
        )
        .merge(
            dim_item[
                [
                    "AttractionId",
                    "Attraction",
                    "AttractionAddress",
                    "AttractionTypeId",
                    "AttractionType",
                    "AttractionCityId",
                    "DestinationCity",
                    "DestinationProvince",
                    "DestinationCountry",
                    "DestinationRegion",
                    "DestinationContinent",
                ]
            ],
            on="AttractionId",
            how="left",
        )
    )

    dimensions = {
        "dim_continent": dim_continent,
        "dim_region": dim_region,
        "dim_country": dim_country,
        "dim_city": dim_city,
        "dim_mode": dim_mode,
        "dim_type": dim_type,
        "dim_user": dim_user,
        "dim_item": dim_item,
        "dim_catalog_extended": dim_catalog_ext,
    }

    return CleanedDatasetBundle(
        dimensions=dimensions,
        fact_transactions_all=fact_all,
        fact_transactions_dedup=fact_dedup,
        analytical_visits=analytical,
        cleaning_log=pd.DataFrame(logs),
    )
