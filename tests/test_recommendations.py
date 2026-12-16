"""Tests for Collaborative, Content-Based, and Hybrid Attraction Recommendations."""

from __future__ import annotations

from models.recommendation import (
    find_similar_attractions,
    load_recommendation_bundle,
    recommend_attractions,
)


def test_recommendation_bundle_and_ranking():
    bundle = load_recommendation_bundle()
    assert bundle is not None
    eval_df = bundle["evaluation"]
    assert set(eval_df["Method"]) == {"Collaborative Filtering", "Content-Based Filtering", "Hybrid"}
    assert (eval_df["Recall@5"] > 0).all()

    recs = recommend_attractions(
        bundle,
        preferred_categories=["Beaches"],
        preferred_cities=["Bali"],
        preferred_mode="Couples",
        visited_attraction_ids=[369],
        exclude_visited=True,
        method="Hybrid",
        top_n=5,
    )
    assert 1 <= len(recs) <= 5
    assert 369 not in recs["AttractionId"].tolist()
    assert (recs["Estimated Preference Score"] >= 0).all() and (recs["Estimated Preference Score"] <= 100).all()


def test_similar_attractions():
    bundle = load_recommendation_bundle()
    assert bundle is not None
    sim = find_similar_attractions(bundle, "Kuta Beach - Bali", top_n=5)
    assert len(sim) == 5
    assert "Kuta Beach - Bali" not in sim["Attraction"].tolist()
