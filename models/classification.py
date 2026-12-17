"""
Classification Pipeline: Tourist Visit Mode Prediction
(Business, Couples, Family, Friends, Solo).
Uses strictly pre-visit user, attraction, and temporal features without target leakage.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

from config.settings import MODELS_DIR, RANDOM_STATE, SEASON_MAP
from database.queries import query_analytical_visits
from models.evaluation import evaluate_classification
from models.preprocessing import (
    CLF_CAT_FEATURES,
    CLF_NUM_FEATURES,
    build_inference_priors,
    compute_split_safe_priors,
    make_preprocessor,
    prepare_dedup_split,
    to_bool_mask,
)

CLF_BUNDLE_PATH: Path = MODELS_DIR / "classification_bundle.joblib"
CLF_META_PATH: Path = MODELS_DIR / "classification_metadata.json"


def _extract_clf_importance(
    pipe: Pipeline,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    pre = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    feat_names = pre.get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.mean(np.abs(model.coef_), axis=0)
    elif X_val is not None and y_val is not None and len(X_val) > 0:
        sub_n = min(1000, len(X_val))
        perm = permutation_importance(
            pipe, X_val.iloc[:sub_n], y_val[:sub_n], n_repeats=3, random_state=RANDOM_STATE, n_jobs=1
        )
        df_imp = pd.DataFrame({"Feature": X_val.columns.tolist(), "Importance": np.maximum(perm.importances_mean, 0.0)})
        tot = df_imp["Importance"].sum()
        df_imp["Importance %"] = (df_imp["Importance"] / tot * 100.0).round(2) if tot > 0 else 0.0
        return df_imp.sort_values("Importance", ascending=False).head(20).reset_index(drop=True)
    else:
        return pd.DataFrame(columns=["Feature", "Importance", "Importance %"])
    df_imp = pd.DataFrame({"Feature": feat_names, "Importance": imp})
    df_imp["Feature"] = (
        df_imp["Feature"]
        .str.replace("^cat__", "", regex=True)
        .str.replace("^num__", "", regex=True)
    )
    tot = df_imp["Importance"].sum()
    df_imp["Importance %"] = (df_imp["Importance"] / tot * 100.0).round(2) if tot > 0 else 0.0
    return df_imp.sort_values("Importance", ascending=False).head(20).reset_index(drop=True)


def train_classification_suite(df: Optional[pd.DataFrame] = None, save: bool = True) -> Dict[str, Any]:
    """Train, cross-validate, and evaluate 5 VisitMode classification models."""
    source_df = df if (df is not None and not df.empty and len(df) >= 100) else query_analytical_visits()
    train_raw, test_raw = prepare_dedup_split(source_df, stratify_col="VisitModeName", test_size=0.2)
    train_feat, _ = compute_split_safe_priors(train_raw, train_raw, is_train=True)
    test_feat, _ = compute_split_safe_priors(train_raw, test_raw, is_train=False)

    le = LabelEncoder()
    y_train = le.fit_transform(train_feat["VisitModeName"].astype(str))
    y_test = le.transform(test_feat["VisitModeName"].astype(str))
    class_names = le.classes_.tolist()

    feature_cols = CLF_CAT_FEATURES + CLF_NUM_FEATURES
    X_train = train_feat[feature_cols]
    X_test = test_feat[feature_cols]

    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=60, tol=1e-2, random_state=RANDOM_STATE
        ),
        "Decision Tree Classifier": DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=30, random_state=RANDOM_STATE
        ),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=45, max_depth=10, min_samples_leaf=20, max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Gradient Boosting Classifier": HistGradientBoostingClassifier(
            max_iter=60, max_depth=5, learning_rate=0.08, random_state=RANDOM_STATE
        ),
        "LightGBM Classifier": LGBMClassifier(
            n_estimators=100, num_leaves=23, learning_rate=0.06, min_child_samples=30,
            subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        ),
    }

    min_cls = int(np.bincount(y_train).min()) if len(y_train) else 0
    cv_splits = min(3, max(min_cls, 2))
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    leaderboard_rows: List[Dict[str, Any]] = []
    trained_pipelines: Dict[str, Pipeline] = {}
    eval_details: Dict[str, Dict[str, Any]] = {}
    feature_importances: Dict[str, pd.DataFrame] = {}

    for name, est in candidates.items():
        pipe = Pipeline(
            steps=[
                ("prep", make_preprocessor(CLF_CAT_FEATURES, CLF_NUM_FEATURES)),
                ("model", est),
            ]
        )
        cv_acc = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="accuracy", n_jobs=1)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None
        ev = evaluate_classification(y_test, y_pred, y_proba, class_names)

        leaderboard_rows.append(
            {
                "Model": name,
                "CV Accuracy (3-Fold)": round(float(cv_acc.mean()), 4),
                **ev["metrics"],
            }
        )
        trained_pipelines[name] = pipe
        eval_details[name] = ev
        feature_importances[name] = _extract_clf_importance(pipe, X_test, y_test)

    leaderboard = pd.DataFrame(leaderboard_rows).sort_values("F1-Score (Weighted)", ascending=False).reset_index(drop=True)
    best_model_name = str(leaderboard.iloc[0]["Model"])
    dedup_full = source_df[~to_bool_mask(source_df["is_exact_duplicate"])].copy()
    if dedup_full.empty:
        dedup_full = source_df.copy()
    inference_priors = build_inference_priors(dedup_full)

    validation_note = (
        f"Best classifier '{best_model_name}' achieves Test Accuracy={leaderboard.iloc[0]['Accuracy']:.4f}, "
        f"Weighted F1={leaderboard.iloc[0]['F1-Score (Weighted)']:.4f}. "
        "Note: 'Business' represents only ~1.2% of transactions, so macro-F1 reflects class imbalance."
    )

    bundle = {
        "version": "1.0.1",
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_names": class_names,
        "label_encoder": le,
        "best_model_name": best_model_name,
        "leaderboard": leaderboard,
        "pipelines": trained_pipelines,
        "eval_details": eval_details,
        "feature_importances": feature_importances,
        "inference_priors": inference_priors,
        "validation_note": validation_note,
    }

    if save:
        joblib.dump(bundle, CLF_BUNDLE_PATH)
        meta = {
            "version": bundle["version"],
            "trained_at_utc": bundle["trained_at_utc"],
            "train_rows": bundle["train_rows"],
            "test_rows": bundle["test_rows"],
            "class_names": class_names,
            "best_model_name": best_model_name,
            "leaderboard": leaderboard.to_dict(orient="records"),
            "validation_note": validation_note,
        }
        CLF_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return bundle


def load_classification_bundle() -> Optional[Dict[str, Any]]:
    if CLF_BUNDLE_PATH.exists():
        try:
            bundle = joblib.load(CLF_BUNDLE_PATH)
            best_name = bundle.get("best_model_name")
            if best_name and best_name in bundle.get("pipelines", {}):
                _ = bundle["pipelines"][best_name].named_steps["prep"].get_feature_names_out()
            return bundle
        except Exception:
            return None
    return None


def predict_visit_mode(
    bundle: Dict[str, Any],
    user_input: Dict[str, Any],
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Predict likely VisitMode and full class probability distribution."""
    chosen = model_name or bundle["best_model_name"]
    pipe: Pipeline = bundle["pipelines"][chosen]
    priors = bundle["inference_priors"]
    class_names: List[str] = bundle["class_names"]

    month = int(user_input.get("VisitMonth", 6))
    year = int(user_input.get("VisitYear", 2019))
    attr_id = user_input.get("AttractionId")
    user_id = user_input.get("UserId")

    row = {
        "UserContinent": user_input.get("UserContinent", "Asia"),
        "UserRegion": user_input.get("UserRegion", "South East Asia"),
        "UserCountry": user_input.get("UserCountry", "Indonesia"),
        "AttractionType": user_input.get("AttractionType", "Beaches"),
        "DestinationCity": user_input.get("DestinationCity", "Bali"),
        "Attraction": user_input.get("Attraction", "Kuta Beach - Bali"),
        "Season": SEASON_MAP.get(month, "Jun-Aug (Dry / Summer Peak)"),
        "VisitYear": year,
        "VisitMonth": month,
        "VisitQuarter": (month - 1) // 3 + 1,
        "is_covid_period_num": 1 if year in (2020, 2021, 2022) else 0,
        "attr_visit_count_prior": float(priors["attr_count_map"].get(attr_id, 500)),
        "user_visit_count_prior": float(priors["user_count_map"].get(user_id, 1)),
    }
    X_one = pd.DataFrame([row])
    pred_idx = int(pipe.predict(X_one)[0])
    pred_label = class_names[pred_idx]

    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba(X_one)[0]
    else:
        probs = np.zeros(len(class_names))
        probs[pred_idx] = 1.0

    prob_df = pd.DataFrame(
        {
            "VisitMode": class_names,
            "Probability %": np.round(probs * 100.0, 2),
        }
    ).sort_values("Probability %", ascending=False).reset_index(drop=True)

    return {
        "model_used": chosen,
        "predicted_mode": pred_label,
        "confidence_pct": round(float(probs[pred_idx] * 100.0), 2),
        "probabilities": prob_df,
    }
