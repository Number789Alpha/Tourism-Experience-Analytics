"""Tests for data loading, cleaning, SQL warehouse integrity, and destination mapping."""

from __future__ import annotations

import pandas as pd

from database.connection import check_database_health
from database.queries import query_analytical_visits, query_table


def test_database_health_and_counts():
    assert check_database_health() is True
    df = query_analytical_visits()
    assert len(df) == 52930
    assert df["UserId"].nunique() == 33530
    assert df["AttractionId"].nunique() == 30
    assert df["Rating"].between(1, 5).all()
    assert df["VisitMonth"].between(1, 12).all()


def test_deduplicated_view_count():
    dedup = query_analytical_visits({"deduplicate_exact": True})
    assert len(dedup) == 49208
    assert not dedup["is_exact_duplicate"].any()


def test_destination_mapping_fixed():
    dim_item = query_table("dim_item")
    cities = set(dim_item["DestinationCity"].unique())
    assert cities == {"Bali", "Malang", "Yogyakarta"}
    assert set(dim_item["DestinationCountry"].unique()) == {"Indonesia"}


def test_extended_catalog_isolation():
    ext = query_table("dim_catalog_extended")
    assert len(ext) == 1698
    assert int(ext["has_transactions"].sum()) == 30


def test_quality_scorecard_bounds():
    sc = query_table("data_quality_scorecard")
    assert not sc.empty
    assert (sc["Score %"] >= 0).all() and (sc["Score %"] <= 100).all()
