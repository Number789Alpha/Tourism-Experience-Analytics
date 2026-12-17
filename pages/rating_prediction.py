"""Module 9: Attraction Rating Prediction (Regression Studio)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from components.charts import render_bar_chart, render_chart_insight, render_data_table
from components.kpi_cards import render_kpi_grid, render_page_header
from components.theme import CHART_SEQUENCE, style_plotly_figure
from database.queries import query_analytical_visits
from models.regression import (
    load_regression_bundle,
    predict_rating_with_uncertainty,
    train_regression_suite,
)


@st.cache_resource(show_spinner="Initializing Rating Regression models...")
def _get_or_build_reg_bundle():
    bundle = load_regression_bundle()
    if bundle is not None:
        return bundle
    full_df = query_analytical_visits()
    return train_regression_suite(full_df, save=True)


def render(df: pd.DataFrame, filter_desc: str) -> None:
    render_page_header(
        "Attraction Rating Prediction (Regression)",
        "Estimate expected tourist satisfaction (1-5 scale) using leak-free historical priors, demographics, visit mode, and attraction attributes.",
        badge="Predictive ML Studio • Regression",
        about=(
            "This interactive ML studio lets travel platforms and experience teams estimate the rating a tourist is likely to give an attraction "
            "before a trip, inspect model evaluation leaderboards (MAE, RMSE, R²), and examine feature drivers."
        ),
    )

    bundle = _get_or_build_reg_bundle()
    lb = bundle["leaderboard"]
    best = lb.iloc[0]

    render_kpi_grid(
        [
            {"label": "Top Regression Model", "value": str(best["Model"]), "sub": f"Version {bundle['version']} • {bundle['trained_at_utc']}", "tone": "info"},
            {"label": "Test RMSE", "value": f"{best['RMSE']:.4f}", "sub": f"3-Fold CV RMSE: {best['CV RMSE (3-Fold)']:.4f}"},
            {"label": "Test MAE", "value": f"{best['MAE']:.4f}", "sub": f"Test MSE: {best['MSE']:.4f}"},
            {"label": "Test R² Score", "value": f"{best['R2']:.4f}", "sub": f"Train {bundle['train_rows']:,} / Test {bundle['test_rows']:,}", "tone": "warn"},
        ],
        cols_per_row=4,
    )

    st.info(bundle["validation_note"])

    tab_pred, tab_eval = st.tabs(["Interactive Rating Estimator", "Model Leaderboard & Error Analysis"])

    with tab_pred:
        st.caption("Estimated ratings are statistical expectations with an 80% empirical prediction interval, not guaranteed individual experiences.")
        meta_df = df if not df.empty else query_analytical_visits()
        items_meta = meta_df[["AttractionId", "Attraction", "AttractionTypeId", "AttractionType", "DestinationCity"]].drop_duplicates().sort_values("Attraction")
        geo_meta = meta_df[["UserContinent", "UserRegion", "UserCountry"]].drop_duplicates().sort_values(["UserContinent", "UserCountry"])

        with st.form("reg_predict_form"):
            c1, c2, c3 = st.columns(3)
            sel_cont = c1.selectbox("Tourist Origin Continent", sorted(geo_meta["UserContinent"].unique().tolist()))
            avail_regs = sorted(geo_meta.loc[geo_meta["UserContinent"] == sel_cont, "UserRegion"].unique().tolist())
            sel_reg = c2.selectbox("Tourist Origin Region", avail_regs)
            avail_ctrys = sorted(geo_meta.loc[geo_meta["UserRegion"] == sel_reg, "UserCountry"].unique().tolist())
            sel_ctry = c3.selectbox("Tourist Origin Country", avail_ctrys)

            c4, c5, c6 = st.columns(3)
            sel_attr = c4.selectbox("Target Attraction", items_meta["Attraction"].tolist())
            sel_mode = c5.selectbox("Visit Mode", sorted(meta_df["VisitModeName"].unique().tolist()))
            sel_month = c6.slider("Visit Month", 1, 12, 7)

            c7, c8 = st.columns(2)
            sel_year = c7.slider("Reference Year", 2013, 2022, 2019)
            sel_model = c8.selectbox("Regression Algorithm", lb["Model"].tolist(), index=0)

            submitted = st.form_submit_button("Estimate Attraction Rating", type="primary")

        if submitted:
            row_item = items_meta[items_meta["Attraction"] == sel_attr].iloc[0]
            res = predict_rating_with_uncertainty(
                bundle,
                {
                    "UserContinent": sel_cont,
                    "UserRegion": sel_reg,
                    "UserCountry": sel_ctry,
                    "VisitModeName": sel_mode,
                    "AttractionId": int(row_item["AttractionId"]),
                    "Attraction": sel_attr,
                    "AttractionTypeId": int(row_item["AttractionTypeId"]),
                    "AttractionType": row_item["AttractionType"],
                    "DestinationCity": row_item["DestinationCity"],
                    "VisitMonth": sel_month,
                    "VisitYear": sel_year,
                },
                model_name=sel_model,
            )

            render_kpi_grid(
                [
                    {"label": "Estimated Rating", "value": f"{res['predicted_rating']:.2f} / 5.00", "sub": f"Model: {res['model_used']}", "tone": "ok" if res["predicted_rating"] >= 4.0 else "warn"},
                    {"label": "80% Prediction Interval", "value": f"{res['interval_80_low']:.2f} – {res['interval_80_high']:.2f}★", "sub": "Empirical residual band"},
                    {"label": "Attraction Historical Prior", "value": f"{res['attr_prior_rating']:.2f}★", "sub": f"{row_item['AttractionType']} • {row_item['DestinationCity']}"},
                ],
                cols_per_row=3,
            )

            hist_list = st.session_state.setdefault("reg_pred_history", [])
            hist_list.insert(
                0,
                {
                    "Attraction": sel_attr,
                    "Origin": f"{sel_ctry} ({sel_cont})",
                    "Mode": sel_mode,
                    "Month": sel_month,
                    "Model": res["model_used"],
                    "Predicted Rating": res["predicted_rating"],
                    "80% Interval": f"{res['interval_80_low']}–{res['interval_80_high']}",
                },
            )

        if st.session_state.get("reg_pred_history"):
            render_data_table(pd.DataFrame(st.session_state["reg_pred_history"][:20]), title="Session Rating Prediction History", key_prefix="reg_hist")

    with tab_eval:
        render_data_table(lb, title="Regression Model Comparison Leaderboard", download_filename="regression_leaderboard.csv", key_prefix="reg_lb")

        c1, c2 = st.columns(2)
        with c1:
            samp = bundle["eval_samples"]
            fig_avp = px.box(samp, x="Actual", y="Predicted", color="Actual", color_discrete_sequence=CHART_SEQUENCE)
            st.plotly_chart(style_plotly_figure(fig_avp, height=380, title=f"Predicted vs Actual Rating Distribution ({best['Model']})"), width="stretch")
            render_chart_insight(
                "Shows how predicted continuous ratings trend upward across actual 1–5★ scores; tight boxes reflect conservative mean-centered predictions."
            )
        with c2:
            fig_res = px.histogram(samp, x="Residual", nbins=35, color_discrete_sequence=[CHART_SEQUENCE[1]])
            st.plotly_chart(style_plotly_figure(fig_res, height=380, title="Prediction Residual Error Distribution (Actual - Predicted)"), width="stretch")
            render_chart_insight(
                f"Residuals (Actual minus Predicted) cluster near 0 (MAE {best['MAE']:.3f}); negative tails correspond to rare unexpected 1–2★ ratings."
            )

        imp_model = st.selectbox("Inspect Feature Importances for Model", lb["Model"].tolist(), key="reg_imp_sel")
        imp_df = bundle["feature_importances"].get(imp_model, pd.DataFrame())
        render_bar_chart(
            imp_df.head(15),
            x="Feature",
            y="Importance %",
            title=f"Top 15 Feature Importances — {imp_model}",
            horizontal=True,
            height=420,
            text_auto=".1f",
            insight=f"Ranks the strongest predictive signals for {imp_model}; historical attraction and user priors carry the highest explanatory share." if not imp_df.empty else None,
        )

        with st.expander("Model Pipeline Maintenance", expanded=False):
            if st.button("Retrain Regression Suite on Full Warehouse", key="retrain_reg_btn"):
                with st.spinner("Retraining 5 regression models on full clean dataset..."):
                    train_regression_suite(query_analytical_visits(), save=True)
                st.cache_resource.clear()
                st.rerun()
