"""
Read-only data ingestion and schema validation for Tourism360 source Excel files.
Original .xlsx workbooks are never modified or overwritten.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd

from config.settings import BASE_DIR, EXPECTED_COLUMNS, RAW_DATA_DIR, SOURCE_FILES


@dataclass
class RawDatasetBundle:
    """Container holding all 10 raw source DataFrames and load metadata."""

    tables: Dict[str, pd.DataFrame]
    file_paths: Dict[str, Path]
    load_log: List[Dict[str, object]] = field(default_factory=list)
    loaded_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )


def resolve_source_path(filename: str) -> Path:
    """Locate a source Excel file in data/raw/ first, then workspace root."""
    raw_candidate = RAW_DATA_DIR / filename
    if raw_candidate.exists():
        return raw_candidate
    root_candidate = BASE_DIR / filename
    if root_candidate.exists():
        return root_candidate
    raise FileNotFoundError(
        f"Required source file '{filename}' was not found in '{RAW_DATA_DIR}' or '{BASE_DIR}'."
    )


def validate_schema(table_key: str, df: pd.DataFrame) -> None:
    """Validate non-empty DataFrame and presence of expected columns."""
    expected = EXPECTED_COLUMNS.get(table_key, [])
    missing_cols = [col for col in expected if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Schema validation failed for '{table_key}': missing columns {missing_cols}. "
            f"Found columns: {list(df.columns)}"
        )
    if df.empty:
        raise ValueError(f"Schema validation failed for '{table_key}': table is empty.")


def load_raw_datasets() -> RawDatasetBundle:
    """Load all 10 source Excel tables in read-only mode and validate schemas."""
    tables: Dict[str, pd.DataFrame] = {}
    file_paths: Dict[str, Path] = {}
    load_log: List[Dict[str, object]] = []

    for key, filename in SOURCE_FILES.items():
        path = resolve_source_path(filename)
        df = pd.read_excel(path, engine="openpyxl")
        validate_schema(key, df)
        tables[key] = df
        file_paths[key] = path
        load_log.append(
            {
                "table_key": key,
                "source_file": filename,
                "file_size_bytes": path.stat().st_size,
                "row_count": int(len(df)),
                "column_count": int(len(df.columns)),
                "columns": ", ".join(df.columns.astype(str).tolist()),
                "status": "VALIDATED",
            }
        )

    return RawDatasetBundle(tables=tables, file_paths=file_paths, load_log=load_log)
