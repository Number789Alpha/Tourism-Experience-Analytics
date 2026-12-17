"""
Parameterized SQL query layer for Tourism360.
All dashboard and analytical queries operate cleanly against the SQL warehouse.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from database.connection import get_engine


def _build_where_clause(filters: Optional[Dict[str, Any]] = None) -> Tuple[str, Dict[str, Any]]:
    """Build parameterized SQL WHERE clause from active UI/API filters."""
    if not filters:
        return "WHERE 1=1", {}

    clauses: List[str] = ["1=1"]
    params: Dict[str, Any] = {}

    if filters.get("deduplicate_exact"):
        clauses.append("is_exact_duplicate = 0")

    if filters.get("exclude_covid"):
        clauses.append("is_covid_period = 0")

    list_fields = [
        ("years", "VisitYear", "yr"),
        ("months", "VisitMonth", "mo"),
        ("continents", "UserContinent", "cont"),
        ("regions", "UserRegion", "reg"),
        ("countries", "UserCountry", "ctry"),
        ("cities", "UserCityEffective", "city"),
        ("destination_cities", "DestinationCity", "dcity"),
        ("attractions", "Attraction", "attr"),
        ("attraction_types", "AttractionType", "atype"),
        ("visit_modes", "VisitModeName", "vmode"),
    ]

    for key, col, prefix in list_fields:
        vals = filters.get(key)
        if vals:
            placeholders = []
            for idx, v in enumerate(vals):
                pname = f"{prefix}_{idx}"
                placeholders.append(f":{pname}")
                params[pname] = v
            clauses.append(f"{col} IN ({', '.join(placeholders)})")

    rating_range = filters.get("rating_range")
    if rating_range and len(rating_range) == 2:
        clauses.append("Rating BETWEEN :r_min AND :r_max")
        params["r_min"] = int(rating_range[0])
        params["r_max"] = int(rating_range[1])

    return "WHERE " + " AND ".join(clauses), params


def query_analytical_visits(
    filters: Optional[Dict[str, Any]] = None,
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """Fetch filtered analytical visit records using parameterized SQL."""
    eng = engine or get_engine()
    where_sql, params = _build_where_clause(filters)
    sql = f"SELECT * FROM analytical_visits {where_sql}"
    with eng.connect() as conn:
        df = pd.read_sql_query(text(sql), conn, params=params)
    bool_cols = [
        "is_covid_period",
        "is_exact_duplicate",
        "is_same_period_conflict",
        "is_repeat_user",
        "is_same_attraction_repeat",
        "is_multi_attraction_user",
        "city_imputed_flag",
        "city_country_mismatch_flag",
        "is_country_placeholder",
    ]
    for col in bool_cols:
        if col in df.columns:
            s = df[col]
            if pd.api.types.is_bool_dtype(s):
                df[col] = s.fillna(False)
            elif pd.api.types.is_numeric_dtype(s):
                df[col] = s.fillna(0).astype(float) != 0.0
            else:
                df[col] = s.astype(str).str.strip().str.lower().isin({"1", "true", "t", "yes", "y"})
    return df


def query_table(table_name: str, limit: Optional[int] = None, engine: Optional[Engine] = None) -> pd.DataFrame:
    """Safely read an allowlisted table from the SQL warehouse."""
    allowed_tables = {
        "dim_continent",
        "dim_region",
        "dim_country",
        "dim_city",
        "dim_mode",
        "dim_type",
        "dim_user",
        "dim_item",
        "dim_catalog_extended",
        "fact_transactions",
        "analytical_visits",
        "data_cleaning_log",
        "data_quality_scorecard",
        "data_anomaly_audit",
        "referential_integrity_audit",
        "raw_table_profiles",
        "app_audit_log",
    }
    if table_name not in allowed_tables:
        raise ValueError(f"Table '{table_name}' is not in the allowlisted warehouse schema.")

    eng = engine or get_engine()
    limit_sql = f" LIMIT {int(limit)}" if limit is not None else ""
    with eng.connect() as conn:
        return pd.read_sql_query(text(f"SELECT * FROM {table_name}{limit_sql}"), conn)


def query_kpi_summary_sql(
    filters: Optional[Dict[str, Any]] = None,
    engine: Optional[Engine] = None,
) -> Dict[str, Any]:
    """Compute core KPIs directly in SQL for cross-verification and speed."""
    eng = engine or get_engine()
    where_sql, params = _build_where_clause(filters)
    sql = f"""
        SELECT
            COUNT(*) AS total_visits,
            COUNT(DISTINCT UserId) AS unique_tourists,
            COUNT(DISTINCT AttractionId) AS total_attractions,
            COUNT(DISTINCT AttractionTypeId) AS total_categories,
            COUNT(DISTINCT UserCountry) AS countries_represented,
            COUNT(DISTINCT UserCityEffective) AS cities_represented,
            ROUND(AVG(CAST(Rating AS FLOAT)), 4) AS avg_rating,
            ROUND(100.0 * SUM(CASE WHEN Rating >= 4 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS satisfaction_rate_pct,
            ROUND(100.0 * SUM(CASE WHEN Rating <= 2 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS low_rating_rate_pct
        FROM analytical_visits
        {where_sql}
    """
    with eng.connect() as conn:
        row = conn.execute(text(sql), params).mappings().first()
    return dict(row) if row else {}


def query_filter_options(engine: Optional[Engine] = None) -> Dict[str, List[Any]]:
    """Return sorted distinct filter choices from the SQL warehouse."""
    eng = engine or get_engine()
    queries = {
        "years": "SELECT DISTINCT VisitYear FROM analytical_visits ORDER BY VisitYear",
        "months": "SELECT DISTINCT VisitMonth FROM analytical_visits ORDER BY VisitMonth",
        "continents": "SELECT DISTINCT UserContinent FROM analytical_visits ORDER BY UserContinent",
        "regions": "SELECT DISTINCT UserRegion FROM analytical_visits ORDER BY UserRegion",
        "countries": "SELECT DISTINCT UserCountry FROM analytical_visits ORDER BY UserCountry",
        "destination_cities": "SELECT DISTINCT DestinationCity FROM analytical_visits ORDER BY DestinationCity",
        "attractions": "SELECT DISTINCT Attraction FROM analytical_visits ORDER BY Attraction",
        "attraction_types": "SELECT DISTINCT AttractionType FROM analytical_visits ORDER BY AttractionType",
        "visit_modes": "SELECT DISTINCT VisitModeName FROM analytical_visits ORDER BY VisitModeName",
    }
    options: Dict[str, List[Any]] = {}
    with eng.connect() as conn:
        for key, q in queries.items():
            res = conn.execute(text(q)).scalars().all()
            options[key] = list(res)
    return options


def append_audit_event(
    event_type: str,
    details: str,
    actor: str = "analyst",
    engine: Optional[Engine] = None,
) -> None:
    """Append an auditable event to app_audit_log."""
    eng = engine or get_engine()
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with eng.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO app_audit_log (event_timestamp, event_type, actor, details) "
                "VALUES (:ts, :et, :ac, :dt)"
            ),
            {"ts": ts, "et": event_type, "ac": actor, "dt": details},
        )
