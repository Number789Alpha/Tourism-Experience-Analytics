"""Tests for KPI math, SQL consistency, statistical tests, forecasting, and exports."""

from __future__ import annotations

import pandas as pd

from analytics.attraction_analysis import analyze_attractions
from analytics.customer_segmentation import analyze_tourist_behavior
from analytics.eda import compute_executive_kpis
from analytics.forecasting import evaluate_and_forecast_visits
from analytics.insights_engine import generate_business_insights
from analytics.statistical_tests import run_hypothesis_tests
from database.queries import query_analytical_visits, query_kpi_summary_sql
from utils.export import build_excel_report, build_pdf_report


def test_kpi_matches_sql():
    df = query_analytical_visits()
    kpis = compute_executive_kpis(df)
    sql_kpis = query_kpi_summary_sql()

    assert kpis["total_visits"] == sql_kpis["total_visits"]
    assert kpis["unique_tourists"] == sql_kpis["unique_tourists"]
    assert abs(kpis["avg_rating"] - sql_kpis["avg_rating"]) < 1e-3
    assert abs(kpis["satisfaction_rate_pct"] - sql_kpis["satisfaction_rate_pct"]) < 0.05


def test_empty_dataframe_safety():
    empty = pd.DataFrame()
    kpis = compute_executive_kpis(empty)
    assert kpis["total_visits"] == 0
    assert kpis["avg_rating"] == 0.0
    assert analyze_attractions(empty)["attractions"].empty
    assert analyze_tourist_behavior(empty)["user_profiles"].empty
    assert generate_business_insights(empty) == []


def test_statistical_tests_and_forecast():
    df = query_analytical_visits()
    tests = run_hypothesis_tests(df)
    assert len(tests) >= 5
    fc = evaluate_and_forecast_visits(df, horizon_months=6)
    assert fc["suitable"] is True
    assert len(fc["forecast"]) == 6


def test_excel_and_pdf_exports():
    df = query_analytical_visits({"years": [2019]})
    attr = analyze_attractions(df)["attractions"]
    xlsx = build_excel_report({"Attractions": attr}, "Test Report", "Year: 2019", "2019")
    pdf = build_pdf_report("Test Report", "2019", "Year: 2019", ["Summary line 1"], {"Attractions": attr})
    assert len(xlsx) > 1000
    assert pdf[:4] == b"%PDF"
