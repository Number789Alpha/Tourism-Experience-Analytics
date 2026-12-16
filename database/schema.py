"""
Relational SQL schema creation, data loading, and processed artifact export.
Maintains strict separation between raw Excel inputs and processed SQL/Parquet outputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from config.settings import PROCESSED_DATA_DIR
from database.connection import get_engine
from utils.data_cleaning import CleanedDatasetBundle, clean_and_build_datasets
from utils.data_loader import load_raw_datasets
from utils.validation import (
    audit_domain_and_hierarchy_anomalies,
    audit_table_profiles,
    check_referential_integrity,
    compute_quality_scorecard,
)


def _create_indexes(engine: Engine) -> None:
    """Create analytical indexes on SQLite/SQL tables for responsive queries."""
    index_stmts = [
        "CREATE INDEX IF NOT EXISTS idx_analytical_year ON analytical_visits (VisitYear);",
        "CREATE INDEX IF NOT EXISTS idx_analytical_month ON analytical_visits (VisitMonth);",
        "CREATE INDEX IF NOT EXISTS idx_analytical_continent ON analytical_visits (UserContinent);",
        "CREATE INDEX IF NOT EXISTS idx_analytical_country ON analytical_visits (UserCountry);",
        "CREATE INDEX IF NOT EXISTS idx_analytical_attraction ON analytical_visits (AttractionId);",
        "CREATE INDEX IF NOT EXISTS idx_analytical_type ON analytical_visits (AttractionType);",
        "CREATE INDEX IF NOT EXISTS idx_analytical_mode ON analytical_visits (VisitModeName);",
        "CREATE INDEX IF NOT EXISTS idx_analytical_user ON analytical_visits (UserId);",
        "CREATE INDEX IF NOT EXISTS idx_analytical_dedup ON analytical_visits (is_exact_duplicate);",
        "CREATE INDEX IF NOT EXISTS idx_fact_user ON fact_transactions (UserId);",
        "CREATE INDEX IF NOT EXISTS idx_fact_attraction ON fact_transactions (AttractionId);",
    ]
    with engine.begin() as conn:
        for stmt in index_stmts:
            conn.execute(text(stmt))


def _ensure_audit_table(engine: Engine) -> None:
    """Create persistent administrative/pipeline audit log table if missing."""
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS app_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    details TEXT NOT NULL
                );
                """
            )
        )


def build_and_persist_warehouse(
    engine: Optional[Engine] = None,
    processed_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """
    Execute end-to-end Phase 4 pipeline:
    1. Load raw Excel files read-only
    2. Run quality & referential integrity audits
    3. Clean & consolidate into star schema
    4. Persist to SQL database and Parquet/CSV processed outputs
    """
    eng = engine or get_engine()
    out_dir = processed_dir or PROCESSED_DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_bundle = load_raw_datasets()
    cleaned: CleanedDatasetBundle = clean_and_build_datasets(raw_bundle.tables)

    table_profiles = audit_table_profiles(raw_bundle.tables)
    fk_audit = check_referential_integrity(raw_bundle.tables)
    anomalies = audit_domain_and_hierarchy_anomalies(raw_bundle.tables)
    scorecard = compute_quality_scorecard(raw_bundle.tables)

    # Persist dimensions
    for dim_name, dim_df in cleaned.dimensions.items():
        dim_df.to_sql(dim_name, eng, if_exists="replace", index=False)

    # Persist facts & analytical view
    cleaned.fact_transactions_all.to_sql("fact_transactions", eng, if_exists="replace", index=False)
    cleaned.analytical_visits.to_sql("analytical_visits", eng, if_exists="replace", index=False)

    # Persist governance & lineage tables
    cleaned.cleaning_log.to_sql("data_cleaning_log", eng, if_exists="replace", index=False)
    scorecard.to_sql("data_quality_scorecard", eng, if_exists="replace", index=False)
    anomalies.to_sql("data_anomaly_audit", eng, if_exists="replace", index=False)
    fk_audit.to_sql("referential_integrity_audit", eng, if_exists="replace", index=False)
    table_profiles.to_sql("raw_table_profiles", eng, if_exists="replace", index=False)

    _create_indexes(eng)
    _ensure_audit_table(eng)

    # Export cleaned CSV/Parquet deliverables in data/processed/
    cleaned.analytical_visits.to_csv(out_dir / "analytical_visits_clean.csv", index=False)
    cleaned.fact_transactions_dedup.to_csv(out_dir / "transactions_dedup_clean.csv", index=False)
    cleaned.dimensions["dim_item"].to_csv(out_dir / "dim_attractions_clean.csv", index=False)
    cleaned.dimensions["dim_user"].to_csv(out_dir / "dim_users_clean.csv", index=False)
    cleaned.cleaning_log.to_csv(out_dir / "cleaning_log.csv", index=False)

    return {
        "loaded_at_utc": raw_bundle.loaded_at_utc,
        "raw_rows": int(sum(len(df) for df in raw_bundle.tables.values())),
        "analytical_rows": int(len(cleaned.analytical_visits)),
        "dedup_rows": int(len(cleaned.fact_transactions_dedup)),
        "scorecard": scorecard,
        "cleaning_log": cleaned.cleaning_log,
    }
