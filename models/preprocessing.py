"""
Leakage-free feature engineering and preprocessing utilities for ML models.
Historical rating/popularity priors are strictly computed Out-Of-Fold (OOF) on
training data (and from train_df -> test_df) so no target value leaks into its features.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.settings import RANDOM_STATE

REG_CAT_FEATURES: List[str] = [
    "UserContinent",
    "UserRegion",
    "UserCountry",
    "VisitModeName",
    "AttractionType",
    "DestinationCity",
    "Attraction",
]

REG_NUM_FEATURES: List[str] = [
    "VisitYear",
    "VisitMonth",
    "VisitQuarter",
    "is_covid_period_num",
    "attr_mean_rating_prior",
    "attr_visit_count_prior",
    "type_mean_rating_prior",
    "user_mean_rating_prior",
    "user_visit_count_prior",
]

CLF_CAT_FEATURES: List[str] = [
    "UserContinent",
    "UserRegion",
    "UserCountry",
    "AttractionType",
    "DestinationCity",
    "Attraction",
    "Season",
]

CLF_NUM_FEATURES: List[str] = [
    "VisitYear",
    "VisitMonth",
    "VisitQuarter",
    "is_covid_period_num",
    "attr_visit_count_prior",
    "user_visit_count_prior",
]


def to_bool_mask(series: pd.Series) -> pd.Series:
    """Safely convert bool, numeric (0/1), or string boolean columns to bool."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float) != 0.0
    lowered = series.astype(str).str.strip().str.lower()
    return lowered.isin({"1", "true", "t", "yes", "y"})


def _smoothed_mean(
    series_group: pd.Series,
    target: pd.Series,
    global_mean: float,
    smoothing: float = 20.0,
) -> Dict[object, float]:
    stats = pd.DataFrame({"g": series_group, "y": target}).groupby("g")["y"].agg(["count", "mean"])
    smoothed = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
    return smoothed.to_dict()


def _apply_priors_from_reference(
    ref_df: pd.DataFrame,
    target_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute priors from ref_df and map onto target_df."""
    out = target_df.copy()
    out["is_covid_period_num"] = to_bool_mask(out["is_covid_period"]).astype(int)
    global_mean = float(ref_df["Rating"].mean())

    attr_map = _smoothed_mean(ref_df["AttractionId"], ref_df["Rating"], global_mean, smoothing=20.0)
    type_map = _smoothed_mean(ref_df["AttractionTypeId"], ref_df["Rating"], global_mean, smoothing=20.0)
    user_map = _smoothed_mean(ref_df["UserId"], ref_df["Rating"], global_mean, smoothing=10.0)
    attr_cnt = ref_df["AttractionId"].value_counts().to_dict()
    user_cnt = ref_df["UserId"].value_counts().to_dict()

    out["attr_mean_rating_prior"] = out["AttractionId"].map(attr_map).fillna(global_mean)
    out["type_mean_rating_prior"] = out["AttractionTypeId"].map(type_map).fillna(global_mean)
    out["user_mean_rating_prior"] = out["UserId"].map(user_map).fillna(global_mean)
    out["attr_visit_count_prior"] = out["AttractionId"].map(attr_cnt).fillna(0).astype(float)
    out["user_visit_count_prior"] = out["UserId"].map(user_cnt).fillna(0).astype(float)
    return out


def compute_split_safe_priors(
    train_df: pd.DataFrame,
    apply_df: pd.DataFrame,
    is_train: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Compute historical aggregate features without target leakage:
    - When is_train=True: uses 5-fold Out-Of-Fold (OOF) mapping on train_df so
      each fold's features depend ONLY on the other 4 folds.
    - When is_train=False: maps aggregates from full train_df onto apply_df.
    """
    if is_train:
        n_splits = min(5, max(len(train_df), 2))
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        parts = []
        for tr_idx, val_idx in kf.split(train_df):
            ref_fold = train_df.iloc[tr_idx]
            val_fold = train_df.iloc[val_idx]
            parts.append(_apply_priors_from_reference(ref_fold, val_fold))
        oof_df = pd.concat(parts, axis=0).sort_index()
        return oof_df, {}

    mapped = _apply_priors_from_reference(train_df, apply_df)
    return mapped, {}


def build_inference_priors(full_dedup_df: pd.DataFrame) -> Dict[str, object]:
    """Build inference-time lookup priors from the clean deduplicated dataset."""
    global_mean = float(full_dedup_df["Rating"].mean())
    return {
        "global_mean": global_mean,
        "attr_mean_map": _smoothed_mean(full_dedup_df["AttractionId"], full_dedup_df["Rating"], global_mean, 20.0),
        "type_mean_map": _smoothed_mean(full_dedup_df["AttractionTypeId"], full_dedup_df["Rating"], global_mean, 20.0),
        "user_mean_map": _smoothed_mean(full_dedup_df["UserId"], full_dedup_df["Rating"], global_mean, 10.0),
        "attr_count_map": full_dedup_df["AttractionId"].value_counts().to_dict(),
        "user_count_map": full_dedup_df["UserId"].value_counts().to_dict(),
    }


def make_preprocessor(cat_cols: List[str], num_cols: List[str]) -> ColumnTransformer:
    """Build consistent sklearn ColumnTransformer for both training and inference."""
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unspecified")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=50, max_categories=30, sparse_output=False)),
        ]
    )
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, cat_cols),
            ("num", num_pipe, num_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def prepare_dedup_split(
    df: pd.DataFrame,
    stratify_col: str | None = None,
    test_size: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Deduplicate exact 6-key interactions and split into train/test deterministically."""
    if df is None or df.empty:
        raise ValueError("Cannot split an empty dataset; ensure source data is loaded.")

    if "is_exact_duplicate" in df.columns:
        dup_mask = to_bool_mask(df["is_exact_duplicate"])
        dedup = df[~dup_mask].copy().reset_index(drop=True)
        if dedup.empty:
            dedup = df.copy().reset_index(drop=True)
    else:
        dedup = df.copy().reset_index(drop=True)

    if len(dedup) < 10:
        raise ValueError(f"Insufficient records ({len(dedup)}) for a {int(test_size*100)}% holdout split.")

    strat = None
    if stratify_col and stratify_col in dedup.columns:
        cand = dedup[stratify_col]
        vc = cand.value_counts()
        if not vc.empty and vc.min() >= 2 and len(vc) > 1:
            strat = cand

    train_df, test_df = train_test_split(
        dedup,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=strat,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
