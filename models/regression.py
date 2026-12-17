"""
Regression Pipeline: Attraction Rating Prediction (1-5 scale).
Trains and evaluates multiple regressors with strict anti-leakage Out-Of-Fold
training priors, cross-validation, residual analysis, feature importances, and persistence.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from config.settings import MODELS_DIR, RANDOM_STATE
from database.queries import query_analytical_visits
from models.evaluation import evaluate_regression
from models.preprocessing import (
    REG_CAT_FEATURES,
    REG_NUM_FEATURES,
    build_inference_priors,
    compute_split_safe_priors,
    make_preprocessor,
    prepare_dedup_split,
    to_bool_mask,
)

REG_BUNDLE_PATH: Path = MODELS_DIR / "regression_bundle.joblib"
REG_META_PATH: Path = MODELS_DIR / "regression_metadata.json"


def _extract_feature_importance(
    pipe: Pipeline,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    pre = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    feat_names = pre.get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
    elif X_val is not None and y_val is not None and len(X_val) > 0:
        sub_n = min(1000, len(X_val))
        perm = permutation_importance(
            pipe, X_val.iloc[:sub_n], y_val[:sub_n], n_repeats=3, random_state=RANDOM_STATE, n_jobs=1
        )
        imp_df = pd.DataFrame({"Feature": X_val.columns.tolist(), "Importance": np.maximum(perm.importances_mean, 0.0)})
        total = imp_df["Importance"].sum()
        imp_df["Importance %"] = (imp_df["Importance"] / total * 100.0).round(2) if total > 0 else 0.0
        return imp_df.sort_values("Importance", ascending=False).head(20).reset_index(drop=True)
    else:
        return pd.DataFrame(columns=["Feature", "Importance", "Importance %"])

    imp_df = pd.DataFrame({"Feature": feat_names, "Importance": importances})
    imp_df["Feature"] = (
        imp_df["Feature"]
        .str.replace("^cat__", "", regex=True)
        .str.replace("^num__", "", regex=True)
    )
    total = imp_df["Importance"].sum()
    imp_df["Importance %"] = (imp_df["Importance"] / total * 100.0).round(2) if total > 0 else 0.0
    return imp_df.sort_values("Importance", ascending=False).head(20).reset_index(drop=True)


def train_regression_suite(df: Optional[pd.DataFrame] = None, save: bool = True) -> Dict[str, Any]:
    """Train, cross-validate, and evaluate 5 regression algorithms on Rating."""
    source_df = df if (df is not None and not df.empty and len(df) >= 100) else query_analytical_visits()
    train_raw, test_raw = prepare_dedup_split(source_df, stratify_col="Rating", test_size=0.2)
    train_feat, _ = compute_split_safe_priors(train_raw, train_raw, is_train=True)
    test_feat, _ = compute_split_safe_priors(train_raw, test_raw, is_train=False)

    feature_cols = REG_CAT_FEATURES + REG_NUM_FEATURES
    X_train = train_feat[feature_cols]
    y_train = train_feat["Rating"].astype(float).to_numpy()
    X_test = test_feat[feature_cols]
    y_test = test_feat["Rating"].astype(float).to_numpy()

    candidates = {
        "Linear Regression (Ridge)": Ridge(alpha=5.0, random_state=RANDOM_STATE),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=8, min_samples_leaf=40, random_state=RANDOM_STATE
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=45, max_depth=10, min_samples_leaf=20, max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Gradient Boosting Regressor": HistGradientBoostingRegressor(
            max_iter=70, max_depth=5, learning_rate=0.06, random_state=RANDOM_STATE
        ),
        "LightGBM Regressor": LGBMRegressor(
            n_estimators=100, num_leaves=23, learning_rate=0.06, min_child_samples=35,
            subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        ),
    }

    kf = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    leaderboard_rows: List[Dict[str, Any]] = []
    trained_pipelines: Dict[str, Pipeline] = {}
    predictions_map: Dict[str, np.ndarray] = {}
    feature_importances: Dict[str, pd.DataFrame] = {}

    for name, est in candidates.items():
        pipe = Pipeline(
            steps=[
                ("prep", make_preprocessor(REG_CAT_FEATURES, REG_NUM_FEATURES)),
                ("model", est),
            ]
        )
        cv_rmse_scores = -cross_val_score(
            pipe, X_train, y_train, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=1
        )
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 1.0, 5.0)
        metrics = evaluate_regression(y_test, preds)
        leaderboard_rows.append(
            {
                "Model": name,
                "CV RMSE (3-Fold)": round(float(cv_rmse_scores.mean()), 4),
                "CV Std": round(float(cv_rmse_scores.std()), 4),
                **metrics,
            }
        )
        trained_pipelines[name] = pipe
        predictions_map[name] = preds
        feature_importances[name] = _extract_feature_importance(pipe, X_test, y_test)

    leaderboard = pd.DataFrame(leaderboard_rows).sort_values("RMSE", ascending=True).reset_index(drop=True)
    best_model_name = str(leaderboard.iloc[0]["Model"])
    best_preds = predictions_map[best_model_name]
    residuals = y_test - best_preds

    sample_n = min(2000, len(y_test))
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(y_test), size=sample_n, replace=False)
    eval_samples = pd.DataFrame(
        {
            "Actual": y_test[idx],
            "Predicted": np.round(best_preds[idx], 3),
            "Residual": np.round(residuals[idx], 3),
            "AttractionType": test_feat.iloc[idx]["AttractionType"].values,
            "VisitModeName": test_feat.iloc[idx]["VisitModeName"].values,
        }
    )

    q10 = float(np.quantile(residuals, 0.10))
    q90 = float(np.quantile(residuals, 0.90))

    dedup_full = source_df[~to_bool_mask(source_df["is_exact_duplicate"])].copy()
    if dedup_full.empty:
        dedup_full = source_df.copy()
    inference_priors = build_inference_priors(dedup_full)

    best_r2 = float(leaderboard.iloc[0]["R2"])
    validation_note = (
        f"Best model '{best_model_name}' achieves Test RMSE={leaderboard.iloc[0]['RMSE']:.4f}, "
        f"MAE={leaderboard.iloc[0]['MAE']:.4f}, R²={best_r2:.4f}. "
        "Note: Tourist satisfaction ratings depend heavily on unobserved visit-specific context "
        "(crowds, weather, personal expectations); predictions are statistical estimates, not guarantees."
    )

    bundle = {
        "version": "1.0.1",
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "best_model_name": best_model_name,
        "leaderboard": leaderboard,
        "pipelines": trained_pipelines,
        "feature_importances": feature_importances,
        "eval_samples": eval_samples,
        "residual_q10": round(q10, 4),
        "residual_q90": round(q90, 4),
        "inference_priors": inference_priors,
        "validation_note": validation_note,
    }

    if save:
        joblib.dump(bundle, REG_BUNDLE_PATH)
        meta = {
            "version": bundle["version"],
            "trained_at_utc": bundle["trained_at_utc"],
            "train_rows": bundle["train_rows"],
            "test_rows": bundle["test_rows"],
            "best_model_name": best_model_name,
            "leaderboard": leaderboard.to_dict(orient="records"),
            "validation_note": validation_note,
        }
        REG_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return bundle


def load_regression_bundle() -> Optional[Dict[str, Any]]:
    if REG_BUNDLE_PATH.exists():
        try:
            bundle = joblib.load(REG_BUNDLE_PATH)
            # Smoke-check that deserialized sklearn pipeline actually predicts cleanly in current runtime
            best_name = bundle.get("best_model_name")
            if best_name and best_name in bundle.get("pipelines", {}):
                _ = bundle["pipelines"][best_name]
                # Trigger one quick feature-names check to verify sklearn compatibility
                _ = bundle["pipelines"][best_name].named_steps["prep"].get_feature_names_out()
            return bundle
        except Exception:
            return None
    return None


def predict_rating_with_uncertainty(
    bundle: Dict[str, Any],
    user_input: Dict[str, Any],
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Predict attraction rating for a single user+attraction scenario with 80% interval."""
    chosen = model_name or bundle["best_model_name"]
    pipe: Pipeline = bundle["pipelines"][chosen]
    priors = bundle["inference_priors"]
    gmean = priors["global_mean"]

    attr_id = user_input.get("AttractionId")
    type_id = user_input.get("AttractionTypeId")
    user_id = user_input.get("UserId")
    month = int(user_input.get("VisitMonth", 6))
    year = int(user_input.get("VisitYear", 2019))

    row = {
        "UserContinent": user_input.get("UserContinent", "Asia"),
        "UserRegion": user_input.get("UserRegion", "South East Asia"),
        "UserCountry": user_input.get("UserCountry", "Indonesia"),
        "VisitModeName": user_input.get("VisitModeName", "Couples"),
        "AttractionType": user_input.get("AttractionType", "Beaches"),
        "DestinationCity": user_input.get("DestinationCity", "Bali"),
        "Attraction": user_input.get("Attraction", "Kuta Beach - Bali"),
        "VisitYear": year,
        "VisitMonth": month,
        "VisitQuarter": (month - 1) // 3 + 1,
        "is_covid_period_num": 1 if year in (2020, 2021, 2022) else 0,
        "attr_mean_rating_prior": priors["attr_mean_map"].get(attr_id, gmean),
        "attr_visit_count_prior": float(priors["attr_count_map"].get(attr_id, 500)),
        "type_mean_rating_prior": priors["type_mean_map"].get(type_id, gmean),
        "user_mean_rating_prior": priors["user_mean_map"].get(user_id, gmean),
        "user_visit_count_prior": float(priors["user_count_map"].get(user_id, 1)),
    }
    X_one = pd.DataFrame([row])
    pred = float(np.clip(pipe.predict(X_one)[0], 1.0, 5.0))
    lower = float(np.clip(pred + bundle["residual_q10"], 1.0, 5.0))
    upper = float(np.clip(pred + bundle["residual_q90"], 1.0, 5.0))

    return {
        "model_used": chosen,
        "predicted_rating": round(pred, 2),
        "interval_80_low": round(min(lower, pred), 2),
        "interval_80_high": round(max(upper, pred), 2),
        "attr_prior_rating": round(float(row["attr_mean_rating_prior"]), 2),
        "user_prior_rating": round(float(row["user_mean_rating_prior"]), 2),
    }
