"""Tests for Regression and VisitMode Classification persisted ML bundles."""

from __future__ import annotations

from models.classification import load_classification_bundle, predict_visit_mode
from models.regression import load_regression_bundle, predict_rating_with_uncertainty


def test_regression_bundle_and_inference():
    bundle = load_regression_bundle()
    assert bundle is not None
    lb = bundle["leaderboard"]
    assert len(lb) >= 4
    # Confirm no severe CV-vs-test leakage gap
    best = lb.iloc[0]
    assert abs(best["CV RMSE (3-Fold)"] - best["RMSE"]) < 0.1

    pred = predict_rating_with_uncertainty(
        bundle,
        {
            "UserContinent": "Asia",
            "UserRegion": "South East Asia",
            "UserCountry": "Indonesia",
            "VisitModeName": "Couples",
            "AttractionId": 640,
            "Attraction": "Sacred Monkey Forest Sanctuary",
            "AttractionTypeId": 63,
            "AttractionType": "Nature & Wildlife Areas",
            "DestinationCity": "Bali",
            "VisitMonth": 7,
            "VisitYear": 2019,
        },
    )
    assert 1.0 <= pred["predicted_rating"] <= 5.0
    assert pred["interval_80_low"] <= pred["predicted_rating"] <= pred["interval_80_high"]


def test_classification_bundle_and_inference():
    bundle = load_classification_bundle()
    assert bundle is not None
    lb = bundle["leaderboard"]
    assert len(lb) >= 4
    res = predict_visit_mode(
        bundle,
        {
            "UserContinent": "Europe",
            "UserRegion": "Western Europe",
            "UserCountry": "United Kingdom",
            "AttractionId": 841,
            "Attraction": "Waterbom Bali",
            "AttractionType": "Water Parks",
            "DestinationCity": "Bali",
            "VisitMonth": 8,
            "VisitYear": 2019,
        },
    )
    assert res["predicted_mode"] in bundle["class_names"]
    assert abs(res["probabilities"]["Probability %"].sum() - 100.0) < 0.5
