"""
Central configuration for Tourism360.
Defines paths, database configuration (via environment variable with SQLite fallback),
verified destination mappings, and default configurable operational thresholds.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any

# Workspace & directory paths
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = DATA_DIR / "models"
REPORTS_DIR: Path = DATA_DIR / "reports"

for _dir in (DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Database configuration (never hardcode external credentials)
DEFAULT_SQLITE_PATH: Path = PROCESSED_DATA_DIR / "tourism360.db"
DATABASE_URI: str = os.environ.get(
    "TOURISM360_DB_URI",
    f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}",
)

# Expected source Excel files (read-only; never modified in place)
SOURCE_FILES: Dict[str, str] = {
    "transaction": "Transaction.xlsx",
    "user": "User.xlsx",
    "city": "City.xlsx",
    "country": "Country.xlsx",
    "region": "Region.xlsx",
    "continent": "Continent.xlsx",
    "mode": "Mode.xlsx",
    "type": "Type.xlsx",
    "item": "Item.xlsx",
    "updated_item": "Updated_Item.xlsx",
}

EXPECTED_COLUMNS: Dict[str, list[str]] = {
    "transaction": [
        "TransactionId",
        "UserId",
        "VisitYear",
        "VisitMonth",
        "VisitMode",
        "AttractionId",
        "Rating",
    ],
    "user": ["UserId", "ContinentId", "RegionId", "CountryId", "CityId"],
    "city": ["CityId", "CityName", "CountryId"],
    "country": ["CountryId", "Country", "RegionId"],
    "region": ["Region", "RegionId", "ContinentId"],
    "continent": ["ContinentId", "Continent"],
    "mode": ["VisitModeId", "VisitMode"],
    "type": ["AttractionTypeId", "AttractionType"],
    "item": [
        "AttractionId",
        "AttractionCityId",
        "AttractionTypeId",
        "Attraction",
        "AttractionAddress",
    ],
    "updated_item": [
        "AttractionId",
        "AttractionCityId",
        "AttractionTypeId",
        "Attraction",
        "AttractionAddress",
    ],
}

# Verified destination mapping for Item.xlsx AttractionCityId {1, 2, 3}.
# Inspection confirmed Item.AttractionCityId {1,2,3} corresponds to Bali, Malang,
# and Yogyakarta (Indonesia), whereas City.xlsx IDs {1,2,3} are Cameroon/Chad cities.
ITEM_DESTINATION_MAPPING: Dict[int, Dict[str, str]] = {
    1: {
        "DestinationCity": "Bali",
        "DestinationProvince": "Bali",
        "DestinationCountry": "Indonesia",
        "DestinationRegion": "South East Asia",
        "DestinationContinent": "Asia",
    },
    2: {
        "DestinationCity": "Malang",
        "DestinationProvince": "East Java",
        "DestinationCountry": "Indonesia",
        "DestinationRegion": "South East Asia",
        "DestinationContinent": "Asia",
    },
    3: {
        "DestinationCity": "Yogyakarta",
        "DestinationProvince": "Special Region of Yogyakarta",
        "DestinationCountry": "Indonesia",
        "DestinationRegion": "South East Asia",
        "DestinationContinent": "Asia",
    },
}

# Month & season helpers
MONTH_NAMES: Dict[int, str] = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr",
    5: "May", 6: "Jun", 7: "Jul", 8: "Aug",
    9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}

SEASON_MAP: Dict[int, str] = {
    12: "Dec-Feb (Wet / Holiday Peak)",
    1: "Dec-Feb (Wet / Holiday Peak)",
    2: "Dec-Feb (Wet / Holiday Peak)",
    3: "Mar-May (Shoulder)",
    4: "Mar-May (Shoulder)",
    5: "Mar-May (Shoulder)",
    6: "Jun-Aug (Dry / Summer Peak)",
    7: "Jun-Aug (Dry / Summer Peak)",
    8: "Jun-Aug (Dry / Summer Peak)",
    9: "Sep-Nov (Shoulder)",
    10: "Sep-Nov (Shoulder)",
    11: "Sep-Nov (Shoulder)",
}

# User-configurable operational KPI targets & monitoring thresholds
# (Explicitly distinguished from observed historical dataset metrics)
DEFAULT_KPI_TARGETS: Dict[str, Any] = {
    "target_avg_rating": 4.25,
    "target_satisfaction_rate_pct": 82.0,
    "target_repeat_visitor_rate_pct": 35.0,
    "max_low_rating_rate_pct": 5.0,
    "min_attraction_visits": 500,
    "rating_drop_z_threshold": -1.5,
    "visit_spike_z_threshold": 2.0,
}

RANDOM_STATE: int = 42
COVID_YEARS: tuple[int, ...] = (2020, 2021, 2022)
