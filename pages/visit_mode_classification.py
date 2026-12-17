"""Module 10: Visit Mode Classification Studio."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import render_bar_chart, render_data_table, render_heatmap_matrix
from components.kpi_cards import render_kpi_grid, render_page_header
from components.theme import HEATMAP_VIBRANT
from database.queries import query_analytical_visits
from models.classification import (
    load_classification_bundle,
    predict_visit_mode,
    train_classification_suite,
)


@st.cache_resource(show_spinner="Initializing Visit Mode classifiers...")
def _get_or_build_clf_bundle():
    bundle = load_classification_bundle()
    if bundle is not None:
        return bundle
    full_df = query_analytical_visits()
    return train_classification_suite(full_df, save=True)


def render(df: pd.DataFrame, filter_desc: str) -> None:
    render_page_header(
        "Visit Mode Prediction (Classification)",
        "Predict likely travel party mode (Business, Couples, Family, Friends, Solo) from pre-visit demographics, attraction attributes, and timing.",
        badge="Predictive ML Studio • Classification",
        about=(
            "This classification studio predicts a traveler's most likely visit mode before arrival so hotels, attractions, and campaign managers "
            "can tailor packages (e.g., family bundles vs. couples retreats) and evaluate multi-class model precision, recall, and ROC-AUC."
        ),
    )

    bundle = _get_or_build_clf_bundle()
    lb = bundle["leaderboard"]
    best = lb.iloc[0]

    render_kpi_grid(
        [
            {"label": "Top Classifier", "value": str(best["Model"]), "sub": f"Version {bundle['version']} • {bundle['trained_at_utc']}", "tone": "info"},
            {"label": "Test Accuracy", "value": f"{best['Accuracy']*100:.2f}%", "sub": f"3-Fold CV: {best['CV Accuracy (3-Fold)']*100:.2f}%"},
            {"label": "Weighted F1-Score", "value": f"{best['F1-Score (Weighted)']:.4f}", "sub": f"Macro F1: {best['F1-Score (Macro)']:.4f}"},
            {"label": "Weighted ROC-AUC", "value": f"{best['ROC-AUC (Weighted OvR)']:.4f}" if best["ROC-AUC (Weighted OvR)"] else "N/A", "sub": f"5 Classes • {bundle['test_rows']:,} test rows", "tone": "ok"},
        ],
        cols_per_row=4,
    )

    st.info(bundle["validation_note"])

    tab_pred, tab_eval = st.tabs(["Interactive Visit Mode Predictor", "Model Leaderboard, Confusion Matrix & Explainability"])

    with tab_pred:
        meta_df = df if not df.empty else query_analytical_visits()
        items_meta = meta_df[["AttractionId", "Attraction", "AttractionType", "DestinationCity"]].drop_duplicates().sort_values("Attraction")
        geo_meta = meta_df[["UserContinent", "UserRegion", "UserCountry"]].drop_duplicates().sort_values(["UserContinent", "UserCountry"])

        with st.form("clf_predict_form"):
            c1, c2, c3 = st.columns(3)
            sel_cont = c1.selectbox("Origin Continent", sorted(geo_meta["UserContinent"].unique().tolist()), key="clf_c")
            avail_regs = sorted(geo_meta.loc[geo_meta["UserContinent"] == sel_cont, "UserRegion"].unique().tolist())
            sel_reg = c2.selectbox("Origin Region", avail_regs, key="clf_r")
            avail_ctrys = sorted(geo_meta.loc[geo_meta["UserRegion"] == sel_reg, "UserCountry"].unique().tolist())
            sel_ctry = c3.selectbox("Origin Country", avail_ctrys, key="clf_ctry")

            c4, c5, c6 = st.columns(3)
            sel_attr = c4.selectbox("Attraction", items_meta["Attraction"].tolist(), key="clf_attr")
            sel_month = c5.slider("Visit Month", 1, 12, 7, key="clf_m")
            sel_year = c6.slider("Reference Year", 2013, 2022, 2019, key="clf_y")

            sel_model = st.selectbox("Classification Model", lb["Model"].tolist(), index=0, key="clf_m_sel")
            submitted = st.form_submit_button("Predict Likely Visit Mode", type="primary")

        if submitted:
            row_item = items_meta[items_meta["Attraction"] == sel_attr].iloc[0]
            res = predict_visit_mode(
                bundle,
                {
                    "UserContinent": sel_cont,
                    "UserRegion": sel_reg,
                    "UserCountry": sel_ctry,
                    "AttractionId": int(row_item["AttractionId"]),
                    "Attraction": sel_attr,
                    "AttractionType": row_item["AttractionType"],
                    "DestinationCity": row_item["DestinationCity"],
                    "VisitMonth": sel_month,
                    "VisitYear": sel_year,
                },
                model_name=sel_model,
            )

            col_a, col_b = st.columns([1, 2])
            with col_a:
                render_kpi_grid(
                    [
                        {"label": "Predicted Visit Mode", "value": res["predicted_mode"], "sub": f"Class Probability: {res['confidence_pct']:.1f}%", "tone": "info"},
                        {"label": "Model Used", "value": res["model_used"], "sub": f"{row_item['AttractionType']} • {row_item['DestinationCity']}"},
                    ],
                    cols_per_row=1,
                )
            with col_b:
                render_bar_chart(
                    res["probabilities"],
                    x="VisitMode",
                    y="Probability %",
                    title="Predicted Class Probabilities (%)",
                    text_auto=".1f",
                    height=320,
                    insight=f"Displays calibrated model confidence across all 5 travel modes; '{res['predicted_mode']}' ranks highest at {res['confidence_pct']:.1f}%.",
                )

            hist_list = st.session_state.setdefault("clf_pred_history", [])
            hist_list.insert(
                0,
                {
                    "Origin": f"{sel_ctry} ({sel_cont})",
                    "Attraction": sel_attr,
                    "Month": sel_month,
                    "Model": res["model_used"],
                    "Predicted Mode": res["predicted_mode"],
                    "Probability %": res["confidence_pct"],
                },
            )

        if st.session_state.get("clf_pred_history"):
            render_data_table(pd.DataFrame(st.session_state["clf_pred_history"][:20]), title="Session Visit Mode Prediction History", key_prefix="clf_hist")

    with tab_eval:
        render_data_table(lb, title="Classification Model Comparison Leaderboard", download_filename="classification_leaderboard.csv", key_prefix="clf_lb")

        inspect_m = st.selectbox("Inspect Confusion Matrix & Class Metrics for Model", lb["Model"].tolist(), key="clf_ev_sel")
        ev = bundle["eval_details"][inspect_m]
        c_classes = bundle["class_names"]
        cm_df = pd.DataFrame(ev["confusion_matrix"], index=c_classes, columns=c_classes)

        c1, c2 = st.columns(2)
        with c1:
            render_heatmap_matrix(
                cm_df,
                title=f"Confusion Matrix (Rows=Actual, Cols=Predicted) — {inspect_m}",
                color_scale=HEATMAP_VIBRANT,
                height=390,
                text_auto=".0f",
                insight="Diagonal cells represent correct classifications; off-diagonal counts show where minority classes like Business/Solo overlap with Couples/Family.",
            )
        with c2:
            render_data_table(ev["per_class_report"], title=f"Per-Class Precision / Recall / F1 — {inspect_m}", key_prefix="clf_per_cls")

        imp_df = bundle["feature_importances"].get(inspect_m, pd.DataFrame())
        render_bar_chart(
            imp_df.head(15),
            x="Feature",
            y="Importance %",
            title=f"Top 15 Feature Importances — {inspect_m}",
            horizontal=True,
            height=420,
            text_auto=".1f",
            insight=f"Reveals the top demographic, temporal, and attraction features driving {inspect_m}'s visit-mode decisions." if not imp_df.empty else None,
        )

        with st.expander("Model Pipeline Maintenance", expanded=False):
            if st.button("Retrain Classification Suite on Full Warehouse", key="retrain_clf_btn"):
                with st.spinner("Retraining 5 classification models on full clean dataset..."):
                    train_classification_suite(query_analytical_visits(), save=True)
                st.cache_resource.clear()
                st.rerun()
