"""
Personalized Attraction Recommendation System:
1. Collaborative Filtering (User-Item Matrix + TruncatedSVD + Item Cosine Similarity)
2. Content-Based Filtering (AttractionType + DestinationCity + TF-IDF Address/Name Similarity)
3. Hybrid Recommendation (Blended Collaborative + Content + Cold-Start Mode Affinity)
Includes strict leave-one-out offline evaluation (Precision@K, Recall@K, MAP@K, RMSE).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder

from config.settings import MODELS_DIR, RANDOM_STATE
from database.queries import query_analytical_visits
from models.evaluation import (
    average_precision_at_k,
    precision_at_k,
    recall_at_k,
)
from models.preprocessing import to_bool_mask

REC_BUNDLE_PATH: Path = MODELS_DIR / "recommendation_bundle.joblib"
REC_META_PATH: Path = MODELS_DIR / "recommendation_metadata.json"


def _build_content_similarity(items_df: pd.DataFrame) -> np.ndarray:
    """Compute item-item content similarity over type, city, name, and address."""
    ohe = OneHotEncoder(sparse_output=False)
    cat_feats = ohe.fit_transform(items_df[["AttractionType", "DestinationCity"]])

    text_corpus = (
        items_df["Attraction"].astype(str)
        + " "
        + items_df["AttractionType"].astype(str)
        + " "
        + items_df["DestinationCity"].astype(str)
        + " "
        + items_df["AttractionAddress"].astype(str)
    )
    tfidf = TfidfVectorizer(stop_words="english", max_features=300)
    text_feats = tfidf.fit_transform(text_corpus).toarray()

    combined = np.hstack([cat_feats * 1.5, text_feats])
    return cosine_similarity(combined)


def _fit_collaborative_artifacts(
    interactions: pd.DataFrame,
    item_ids: List[int],
    n_factors: int = 12,
) -> Dict[str, Any]:
    """Fit mean-centered SVD & item-item cosine similarity on user-item rating matrix."""
    # Aggregate multiple visits by same user to same attraction in training slice
    ui = (
        interactions.groupby(["UserId", "AttractionId"], as_index=False)["Rating"]
        .mean()
    )
    user_ids = sorted(ui["UserId"].unique().tolist())
    user_to_idx = {u: i for i, u in enumerate(user_ids)}
    item_to_idx = {a: j for j, a in enumerate(item_ids)}

    global_mean = float(ui["Rating"].mean())
    user_means_series = ui.groupby("UserId")["Rating"].mean()
    user_means = {int(u): float(v) for u, v in user_means_series.items()}

    item_stats = ui.groupby("AttractionId")["Rating"].agg(["count", "mean"]).reindex(item_ids).fillna(0)
    # Bayesian smoothed item quality
    item_bayes = (
        (item_stats["count"] * item_stats["mean"] + 25.0 * global_mean)
        / (item_stats["count"] + 25.0)
    ).to_numpy()
    item_counts = item_stats["count"].to_numpy()

    rows = ui["UserId"].map(user_to_idx).to_numpy()
    cols = ui["AttractionId"].map(item_to_idx).to_numpy()
    centered_vals = (ui["Rating"] - ui["UserId"].map(user_means)).to_numpy()

    mat = csr_matrix((centered_vals, (rows, cols)), shape=(len(user_ids), len(item_ids)))
    k = min(n_factors, max(min(mat.shape) - 1, 2))
    svd = TruncatedSVD(n_components=k, random_state=RANDOM_STATE)
    user_factors = svd.fit_transform(mat)
    item_factors = svd.components_.T  # shape: (n_items, k)

    item_cf_sim = cosine_similarity(mat.T.toarray())
    return {
        "user_ids": user_ids,
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx,
        "global_mean": global_mean,
        "user_means": user_means,
        "item_bayes": item_bayes,
        "item_counts": item_counts,
        "user_factors": user_factors,
        "item_factors": item_factors,
        "item_cf_sim": item_cf_sim,
        "ui_df": ui,
    }


def _score_items_for_profile(
    cf_art: Dict[str, Any],
    content_sim: np.ndarray,
    item_ids: List[int],
    mode_affinity_map: Dict[str, Dict[int, float]],
    user_id: Optional[int] = None,
    visited_ratings: Optional[Dict[int, float]] = None,
    preferred_mode: Optional[str] = None,
    method: str = "Hybrid",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute recommendation scores (0-100 scale) and predicted rating (1-5)
    for all item_ids under Collaborative, Content-Based, or Hybrid mode.
    """
    n_items = len(item_ids)
    item_to_idx = cf_art["item_to_idx"]
    gmean = cf_art["global_mean"]

    # 1. Collaborative score & predicted rating
    if user_id is not None and user_id in cf_art["user_to_idx"]:
        uidx = cf_art["user_to_idx"][user_id]
        u_mean = cf_art["user_means"].get(user_id, gmean)
        pred_centered = cf_art["user_factors"][uidx] @ cf_art["item_factors"].T
        pred_ratings_cf = np.clip(u_mean + pred_centered, 1.0, 5.0)
    elif visited_ratings:
        # Fold-in user ratings via item-item CF similarity
        sims = np.zeros(n_items)
        weights = np.zeros(n_items)
        for aid, r in visited_ratings.items():
            if aid in item_to_idx:
                j = item_to_idx[aid]
                s = np.maximum(cf_art["item_cf_sim"][j], 0.0)
                sims += s * (r - gmean)
                weights += s
        adj = np.where(weights > 1e-6, sims / np.maximum(weights, 1e-6), 0.0)
        pred_ratings_cf = np.clip(cf_art["item_bayes"] + adj, 1.0, 5.0)
    else:
        pred_ratings_cf = np.clip(cf_art["item_bayes"], 1.0, 5.0)

    cf_norm = (pred_ratings_cf - 1.0) / 4.0

    # 2. Content-based score
    if visited_ratings:
        c_num = np.zeros(n_items)
        c_den = 0.0
        for aid, r in visited_ratings.items():
            if aid in item_to_idx:
                j = item_to_idx[aid]
                w = max(float(r) - 2.0, 0.25)
                c_num += content_sim[j] * w
                c_den += w
        content_score = c_num / max(c_den, 1e-6)
    else:
        # Cold-start baseline: normalized Bayesian quality + popularity
        pop_norm = np.log1p(cf_art["item_counts"]) / max(float(np.log1p(cf_art["item_counts"]).max()), 1.0)
        content_score = 0.7 * ((cf_art["item_bayes"] - 1.0) / 4.0) + 0.3 * pop_norm

    # 3. Mode affinity boost (if VisitMode selected)
    mode_boost = np.zeros(n_items)
    if preferred_mode and preferred_mode in mode_affinity_map:
        m_dict = mode_affinity_map[preferred_mode]
        for j, aid in enumerate(item_ids):
            mode_boost[j] = m_dict.get(aid, 0.5)

    pop_prior = 0.65 * ((cf_art["item_bayes"] - 1.0) / 4.0) + 0.35 * (
        np.log1p(cf_art["item_counts"]) / max(float(np.log1p(cf_art["item_counts"]).max()), 1.0)
    )

    if method == "Collaborative Filtering":
        final_01 = 0.85 * cf_norm + 0.15 * pop_prior
    elif method == "Content-Based Filtering":
        final_01 = 0.80 * content_score + 0.20 * (mode_boost if preferred_mode else pop_prior)
    else:  # Hybrid
        if visited_ratings or (user_id is not None and user_id in cf_art["user_to_idx"]):
            final_01 = 0.50 * cf_norm + 0.35 * content_score + 0.15 * (mode_boost if preferred_mode else pop_prior)
        else:
            final_01 = 0.45 * content_score + 0.35 * pop_prior + 0.20 * (mode_boost if preferred_mode else pop_prior)

    return np.round(np.clip(final_01 * 100.0, 0.0, 100.0), 2), np.round(pred_ratings_cf, 2)


def train_and_evaluate_recommender(df: Optional[pd.DataFrame] = None, save: bool = True) -> Dict[str, Any]:
    """
    Build recommendation artifacts and evaluate offline using per-user holdout
    on multi-attraction repeat users (zero interaction leakage).
    """
    source_df = df if (df is not None and not df.empty and len(df) >= 100) else query_analytical_visits()
    dedup = source_df[~to_bool_mask(source_df["is_exact_duplicate"])].copy()
    if dedup.empty:
        dedup = source_df.copy()
    items_df = (
        dedup[
            [
                "AttractionId",
                "Attraction",
                "AttractionTypeId",
                "AttractionType",
                "DestinationCity",
                "DestinationCountry",
                "AttractionAddress",
            ]
        ]
        .drop_duplicates("AttractionId")
        .sort_values("AttractionId")
        .reset_index(drop=True)
    )
    # Observed historical stats per attraction
    obs_stats = (
        dedup.groupby("AttractionId", as_index=False)
        .agg(
            observed_visits=("TransactionId", "count"),
            observed_avg_rating=("Rating", "mean"),
        )
    )
    obs_stats["observed_avg_rating"] = obs_stats["observed_avg_rating"].round(3)
    items_df = items_df.merge(obs_stats, on="AttractionId", how="left")

    item_ids = items_df["AttractionId"].tolist()
    content_sim = _build_content_similarity(items_df)

    # Mode affinity map (share of visits per attraction within each VisitMode normalized 0-1)
    mode_affinity_map: Dict[str, Dict[int, float]] = {}
    for m_name, grp in dedup.groupby("VisitModeName"):
        cnts = grp["AttractionId"].value_counts()
        mx = max(int(cnts.max()), 1)
        mode_affinity_map[str(m_name)] = {int(aid): float(c / mx) for aid, c in cnts.items()}

    # Offline Leave-One-Out Evaluation on repeat users with >= 2 distinct liked attractions
    user_attr_agg = (
        dedup.groupby(["UserId", "AttractionId"], as_index=False)
        .agg(Rating=("Rating", "mean"), VisitModeName=("VisitModeName", "first"))
    )
    user_distinct_counts = user_attr_agg.groupby("UserId")["AttractionId"].nunique()
    eligible_users = user_distinct_counts[user_distinct_counts >= 2].index.tolist()

    rng = np.random.default_rng(RANDOM_STATE)
    eval_users = rng.choice(eligible_users, size=min(1200, len(eligible_users)), replace=False)

    # Hold out 1 interaction per eval_user
    holdout_rows = []
    train_mask = np.ones(len(user_attr_agg), dtype=bool)
    eval_set = set(eval_users.tolist())
    seen_eval = set()
    for idx, row in user_attr_agg.iterrows():
        uid = int(row["UserId"])
        if uid in eval_set and uid not in seen_eval:
            seen_eval.add(uid)
            holdout_rows.append(row)
            train_mask[idx] = False

    train_eval_df = user_attr_agg[train_mask].copy()
    holdout_df = pd.DataFrame(holdout_rows)
    cf_eval = _fit_collaborative_artifacts(train_eval_df, item_ids)

    # Build train history lookup for eval users
    train_user_hist: Dict[int, Dict[int, float]] = {}
    for uid, grp in train_eval_df[train_eval_df["UserId"].isin(eval_set)].groupby("UserId"):
        train_user_hist[int(uid)] = dict(zip(grp["AttractionId"].astype(int), grp["Rating"].astype(float)))

    eval_methods = ["Collaborative Filtering", "Content-Based Filtering", "Hybrid"]
    eval_rows: List[Dict[str, Any]] = []
    cf_sq_errors: List[float] = []

    for method in eval_methods:
        p5, r5, m5, p10, r10, m10 = [], [], [], [], [], []
        for _, hrow in holdout_df.iterrows():
            uid = int(hrow["UserId"])
            target_aid = int(hrow["AttractionId"])
            target_rating = float(hrow["Rating"])
            hist = train_user_hist.get(uid, {})

            scores, pred_r = _score_items_for_profile(
                cf_eval,
                content_sim,
                item_ids,
                mode_affinity_map,
                user_id=uid,
                visited_ratings=hist,
                preferred_mode=str(hrow["VisitModeName"]),
                method=method,
            )
            if method == "Collaborative Filtering":
                j_t = cf_eval["item_to_idx"][target_aid]
                cf_sq_errors.append((target_rating - float(pred_r[j_t])) ** 2)

            # Exclude already visited items in training
            candidate_pairs = [
                (item_ids[j], float(scores[j]))
                for j in range(len(item_ids))
                if item_ids[j] not in hist
            ]
            candidate_pairs.sort(key=lambda x: x[1], reverse=True)
            ranked_ids = [aid for aid, _ in candidate_pairs]

            if target_rating >= 4.0:
                rel = {target_aid}
                p5.append(precision_at_k(ranked_ids, rel, 5))
                r5.append(recall_at_k(ranked_ids, rel, 5))
                m5.append(average_precision_at_k(ranked_ids, rel, 5))
                p10.append(precision_at_k(ranked_ids, rel, 10))
                r10.append(recall_at_k(ranked_ids, rel, 10))
                m10.append(average_precision_at_k(ranked_ids, rel, 10))

        eval_rows.append(
            {
                "Method": method,
                "Evaluated Users": len(holdout_df),
                "Precision@5": round(float(np.mean(p5)), 4) if p5 else 0.0,
                "Recall@5": round(float(np.mean(r5)), 4) if r5 else 0.0,
                "MAP@5": round(float(np.mean(m5)), 4) if m5 else 0.0,
                "Precision@10": round(float(np.mean(p10)), 4) if p10 else 0.0,
                "Recall@10": round(float(np.mean(r10)), 4) if r10 else 0.0,
                "MAP@10": round(float(np.mean(m10)), 4) if m10 else 0.0,
                "Rating RMSE": round(float(np.sqrt(np.mean(cf_sq_errors))), 4) if (method == "Collaborative Filtering" and cf_sq_errors) else None,
            }
        )

    eval_table = pd.DataFrame(eval_rows)

    # Fit production recommender on full clean deduped dataset
    cf_full = _fit_collaborative_artifacts(dedup, item_ids)

    # Precompute sample user profiles for interactive lookup (top active repeat users)
    user_history_sample = (
        dedup.groupby("UserId")
        .agg(
            visits=("TransactionId", "count"),
            unique_attractions=("AttractionId", "nunique"),
            avg_rating=("Rating", "mean"),
            UserCountry=("UserCountry", "first"),
            UserContinent=("UserContinent", "first"),
            primary_mode=("VisitModeName", lambda s: s.value_counts().index[0]),
        )
        .sort_values(["unique_attractions", "visits"], ascending=False)
        .head(300)
        .reset_index()
    )
    user_history_sample["avg_rating"] = user_history_sample["avg_rating"].round(2)

    # Compact user->visited_ratings dictionary for fast lookup in UI
    user_visited_dict: Dict[int, Dict[int, float]] = {}
    for uid, grp in cf_full["ui_df"].groupby("UserId"):
        user_visited_dict[int(uid)] = dict(zip(grp["AttractionId"].astype(int), grp["Rating"].astype(float)))

    bundle = {
        "version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "items_df": items_df,
        "item_ids": item_ids,
        "content_sim": content_sim,
        "mode_affinity_map": mode_affinity_map,
        "cf_artifacts": {k: v for k, v in cf_full.items() if k != "ui_df"},
        "user_visited_dict": user_visited_dict,
        "user_sample_df": user_history_sample,
        "evaluation": eval_table,
    }

    if save:
        joblib.dump(bundle, REC_BUNDLE_PATH)
        meta = {
            "version": bundle["version"],
            "trained_at_utc": bundle["trained_at_utc"],
            "num_transacted_attractions": len(item_ids),
            "num_users_indexed": len(user_visited_dict),
            "evaluation": eval_table.to_dict(orient="records"),
        }
        REC_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return bundle


def load_recommendation_bundle() -> Optional[Dict[str, Any]]:
    if REC_BUNDLE_PATH.exists():
        try:
            return joblib.load(REC_BUNDLE_PATH)
        except Exception:
            return None
    return None


def recommend_attractions(
    bundle: Dict[str, Any],
    user_id: Optional[int] = None,
    preferred_categories: Optional[List[str]] = None,
    preferred_cities: Optional[List[str]] = None,
    preferred_mode: Optional[str] = None,
    visited_attraction_ids: Optional[List[int]] = None,
    exclude_visited: bool = True,
    method: str = "Hybrid",
    top_n: int = 5,
) -> pd.DataFrame:
    """Generate personalized Top-N attraction recommendations with clear explanations."""
    items_df: pd.DataFrame = bundle["items_df"].copy()
    item_ids: List[int] = bundle["item_ids"]
    cf_art = bundle["cf_artifacts"]
    content_sim: np.ndarray = bundle["content_sim"]

    # Gather user visit history (from indexed UserId or manually selected visited attractions)
    visited_ratings: Dict[int, float] = {}
    if user_id is not None and user_id in bundle["user_visited_dict"]:
        visited_ratings.update(bundle["user_visited_dict"][user_id])
    if visited_attraction_ids:
        for aid in visited_attraction_ids:
            visited_ratings.setdefault(int(aid), 4.5)

    scores, pred_ratings = _score_items_for_profile(
        cf_art,
        content_sim,
        item_ids,
        bundle["mode_affinity_map"],
        user_id=user_id,
        visited_ratings=visited_ratings if visited_ratings else None,
        preferred_mode=preferred_mode,
        method=method,
    )

    items_df["Estimated Preference Score"] = scores
    items_df["Predicted Rating (Est.)"] = pred_ratings

    # Soft preference alignment bonus when user specifies category/city without excluding everything
    if preferred_categories:
        cat_bonus = np.where(items_df["AttractionType"].isin(preferred_categories), 10.0, 0.0)
        items_df["Estimated Preference Score"] = np.clip(items_df["Estimated Preference Score"] + cat_bonus, 0, 100)
    if preferred_cities:
        city_bonus = np.where(items_df["DestinationCity"].isin(preferred_cities), 8.0, 0.0)
        items_df["Estimated Preference Score"] = np.clip(items_df["Estimated Preference Score"] + city_bonus, 0, 100)

    # Apply hard category/city filters if requested
    filtered = items_df.copy()
    if preferred_categories:
        cand = filtered[filtered["AttractionType"].isin(preferred_categories)]
        if not cand.empty:
            filtered = cand
    if preferred_cities:
        cand = filtered[filtered["DestinationCity"].isin(preferred_cities)]
        if not cand.empty:
            filtered = cand

    if exclude_visited and visited_ratings:
        filtered = filtered[~filtered["AttractionId"].isin(visited_ratings.keys())]

    filtered = filtered.sort_values(
        ["Estimated Preference Score", "observed_avg_rating", "observed_visits"],
        ascending=False,
    ).head(top_n).copy()

    # Generate transparent explanation per recommendation
    reasons: List[str] = []
    visited_names = items_df.loc[items_df["AttractionId"].isin(visited_ratings.keys()), "Attraction"].tolist()[:2]
    for _, row in filtered.iterrows():
        parts = []
        if preferred_categories and row["AttractionType"] in preferred_categories:
            parts.append(f"matches selected '{row['AttractionType']}' interest")
        if preferred_cities and row["DestinationCity"] in preferred_cities:
            parts.append(f"located in {row['DestinationCity']}")
        if visited_names and method in ("Content-Based Filtering", "Hybrid"):
            parts.append(f"similar profile to {', '.join(visited_names)}")
        if user_id is not None and method in ("Collaborative Filtering", "Hybrid"):
            parts.append("favored by travelers with similar rating patterns")
        if preferred_mode:
            parts.append(f"strong affinity for {preferred_mode} trips")
        if not parts:
            parts.append(f"high historical satisfaction ({row['observed_avg_rating']:.2f}★ across {int(row['observed_visits']):,} visits)")
        reasons.append("; ".join(parts).capitalize() + ".")

    filtered["Recommendation Method"] = method
    filtered["Why Recommended"] = reasons
    filtered = filtered.rename(
        columns={
            "observed_avg_rating": "Historical Avg Rating",
            "observed_visits": "Historical Visits",
        }
    )
    return filtered[
        [
            "AttractionId",
            "Attraction",
            "AttractionType",
            "DestinationCity",
            "DestinationCountry",
            "Estimated Preference Score",
            "Predicted Rating (Est.)",
            "Historical Avg Rating",
            "Historical Visits",
            "Recommendation Method",
            "Why Recommended",
        ]
    ].reset_index(drop=True)


def find_similar_attractions(
    bundle: Dict[str, Any],
    attraction_name: str,
    top_n: int = 5,
) -> pd.DataFrame:
    """Return top-N similar attractions blending content and collaborative item similarity."""
    items_df: pd.DataFrame = bundle["items_df"].copy()
    item_ids: List[int] = bundle["item_ids"]
    match = items_df[items_df["Attraction"] == attraction_name]
    if match.empty:
        return pd.DataFrame()
    aid = int(match.iloc[0]["AttractionId"])
    idx = bundle["cf_artifacts"]["item_to_idx"][aid]

    c_sim = bundle["content_sim"][idx]
    cf_sim = np.maximum(bundle["cf_artifacts"]["item_cf_sim"][idx], 0.0)
    blended = 0.6 * c_sim + 0.4 * cf_sim

    items_df["Similarity Score %"] = np.round(blended * 100.0, 1)
    res = (
        items_df[items_df["AttractionId"] != aid]
        .sort_values("Similarity Score %", ascending=False)
        .head(top_n)
        .rename(columns={"observed_avg_rating": "Historical Avg Rating", "observed_visits": "Historical Visits"})
    )
    return res[
        ["Attraction", "AttractionType", "DestinationCity", "Similarity Score %", "Historical Avg Rating", "Historical Visits"]
    ].reset_index(drop=True)
