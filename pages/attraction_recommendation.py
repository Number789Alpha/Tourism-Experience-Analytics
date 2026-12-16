"""Module 11: Personalized Attraction Recommendation System."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import render_bar_chart, render_data_table
from components.kpi_cards import render_kpi_grid, render_page_header
from database.queries import query_table
from models.recommendation import (
    find_similar_attractions,
    load_recommendation_bundle,
    recommend_attractions,
    train_and_evaluate_recommender,
)


@st.cache_resource(show_spinner="Loading persisted Recommendation Engine...")
def _get_rec_bundle():
    return load_recommendation_bundle()


def render(df: pd.DataFrame, filter_desc: str) -> None:
    render_page_header(
        "Personalized Attraction Recommendation Studio",
        "Collaborative Filtering (SVD), Content-Based Similarity, and Hybrid attraction recommendations with explainable reasoning.",
        badge="Tourist Experience & Recommendation Engine",
        about=(
            "This recommendation studio helps tourists and travel platforms discover best-fit attractions via Collaborative Filtering, "
            "Content-Based similarity, or Hybrid scoring—supporting cold-start preferences, visited exclusions, and offline MAP@K evaluation."
        ),
    )

    bundle = _get_rec_bundle()
    if bundle is None:
        st.warning("No saved recommendation bundle found.")
        if st.button("Build & Evaluate Recommender Now"):
            with st.spinner("Training SVD + Content Similarity + Offline Evaluation..."):
                bundle = train_and_evaluate_recommender(df, save=True)
            st.cache_resource.clear()
            st.rerun()
        return

    eval_df = bundle["evaluation"]
    hyb = eval_df[eval_df["Method"] == "Hybrid"].iloc[0]

    render_kpi_grid(
        [
            {"label": "Core Transacted Attractions", "value": str(len(bundle["item_ids"])), "sub": "Bali • Malang • Yogyakarta"},
            {"label": "Indexed Tourist Profiles", "value": f"{len(bundle['user_visited_dict']):,}", "sub": "Deduplicated interaction matrix"},
            {"label": "Hybrid Recall@5 / @10", "value": f"{hyb['Recall@5']*100:.1f}% / {hyb['Recall@10']*100:.1f}%", "sub": f"MAP@5: {hyb['MAP@5']:.4f}", "tone": "ok"},
            {"label": "Collaborative Rating RMSE", "value": f"{eval_df.loc[eval_df['Method']=='Collaborative Filtering', 'Rating RMSE'].values[0]:.4f}", "sub": f"Evaluated on {int(hyb['Evaluated Users']):,} repeat users", "tone": "info"},
        ],
        cols_per_row=4,
    )

    tab_rec, tab_sim, tab_eval, tab_cat = st.tabs(
        [
            "Personalized Recommendations",
            "Similar Attraction Discovery",
            "Offline Evaluation",
            "Extended Catalog (Updated_Item)",
        ]
    )

    items_df = bundle["items_df"]
    sample_users = bundle["user_sample_df"]
    all_cats = sorted(items_df["AttractionType"].unique().tolist())
    all_cities = sorted(items_df["DestinationCity"].unique().tolist())
    all_attrs = sorted(items_df["Attraction"].tolist())
    attr_name_to_id = dict(zip(items_df["Attraction"], items_df["AttractionId"]))

    with tab_rec:
        c_mode1, c_mode2 = st.columns(2)
        profile_mode = c_mode1.radio(
            "Tourist Profile Mode",
            ["Existing Tourist Profile", "Cold-Start / Custom Preferences"],
            horizontal=True,
            key="rec_prof_mode",
        )
        method = c_mode2.selectbox(
            "Recommendation Algorithm",
            ["Hybrid", "Collaborative Filtering", "Content-Based Filtering"],
            index=0,
            key="rec_method",
        )

        selected_user_id = None
        if profile_mode == "Existing Tourist Profile":
            user_labels = {
                int(r["UserId"]): f"User {int(r['UserId'])} — {r['UserCountry']} | {int(r['unique_attractions'])} attractions | {r['primary_mode']} (Avg {r['avg_rating']}★)"
                for _, r in sample_users.iterrows()
            }
            chosen_uid = st.selectbox(
                "Select Indexed Tourist Profile (Top Active Repeat Tourists)",
                list(user_labels.keys()),
                format_func=lambda u: user_labels[u],
                key="rec_uid_sel",
            )
            selected_user_id = int(chosen_uid)
            visited_map = bundle["user_visited_dict"].get(selected_user_id, {})
            if visited_map:
                vis_df = items_df[items_df["AttractionId"].isin(visited_map.keys())][["Attraction", "AttractionType", "DestinationCity"]].copy()
                vis_df["User Rating"] = vis_df.index.map(lambda i: visited_map[int(items_df.loc[i, "AttractionId"])])
                with st.expander(f"Tourist {selected_user_id} Visit History ({len(vis_df)} attractions)", expanded=False):
                    st.dataframe(vis_df, width="stretch", hide_index=True)

        f1, f2, f3 = st.columns(3)
        pref_cats = f1.multiselect("Preferred Categories (Optional)", all_cats, key="rec_cats")
        pref_cities = f2.multiselect("Preferred Destination Cities (Optional)", all_cities, key="rec_cities")
        pref_mode = f3.selectbox("Travel Visit Mode", ["Any", "Couples", "Family", "Friends", "Solo", "Business"], key="rec_vmode")

        f4, f5, f6 = st.columns([2, 1, 1])
        manual_visited = f4.multiselect("Previously Visited Attractions (Optional)", all_attrs, key="rec_vis")
        exclude_visited = f5.checkbox("Exclude Visited", value=True, key="rec_excl")
        top_n = f6.radio("Top N", [5, 10], horizontal=True, key="rec_topn")

        recs = recommend_attractions(
            bundle,
            user_id=selected_user_id,
            preferred_categories=pref_cats or None,
            preferred_cities=pref_cities or None,
            preferred_mode=None if pref_mode == "Any" else pref_mode,
            visited_attraction_ids=[int(attr_name_to_id[a]) for a in manual_visited] if manual_visited else None,
            exclude_visited=exclude_visited,
            method=method,
            top_n=top_n,
        )

        st.caption(
            "Notice: **Estimated Preference Score (0-100)** & **Predicted Rating** are model-computed estimates, "
            "shown separately from **Historical Avg Rating** observed in past transactions."
        )

        if recs.empty:
            st.info("No candidate attractions remain after exclusions/filters. Try relaxing category or exclusion filters.")
        else:
            for rank, row in recs.iterrows():
                st.markdown(
                    f"""
                    <div class="t360-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                            <div>
                                <span class="t360-badge t360-badge-info">#{rank+1}</span>
                                <b style="font-size:1.05rem; margin-left:0.35rem;">{row['Attraction']}</b>
                                <span style="opacity:0.8; font-size:0.88rem;"> — {row['AttractionType']} • {row['DestinationCity']}, {row['DestinationCountry']}</span>
                            </div>
                            <div>
                                <span class="t360-badge t360-badge-ok">Match Score: {row['Estimated Preference Score']:.1f}/100</span>
                                <span class="t360-badge t360-badge-info">Est. Rating: {row['Predicted Rating (Est.)']:.2f}★</span>
                            </div>
                        </div>
                        <div style="margin-top:0.45rem; font-size:0.87rem; opacity:0.9;">
                            <b>Historical Benchmark:</b> {row['Historical Avg Rating']:.2f}★ across {int(row['Historical Visits']):,} visits &nbsp;|&nbsp;
                            <b>Method:</b> {row['Recommendation Method']}<br/>
                            <b>Why Recommended:</b> {row['Why Recommended']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            render_data_table(recs, title="Structured Recommendation Output", download_filename="attraction_recommendations.csv", key_prefix="rec_out")

    with tab_sim:
        anchor = st.selectbox("Select an Attraction to Discover Similar Alternatives", all_attrs, key="rec_sim_anchor")
        sim_n = st.slider("Number of Similar Attractions", 3, 15, 5, key="rec_sim_n")
        sim_df = find_similar_attractions(bundle, anchor, top_n=sim_n)
        render_data_table(sim_df, title=f"Attractions Most Similar to '{anchor}'", download_filename="similar_attractions.csv", key_prefix="rec_sim_tbl")

    with tab_eval:
        st.caption("Leave-One-Out Offline Evaluation on repeat tourists (>=2 distinct attractions), preventing interaction leakage.")
        render_data_table(eval_df, title="Recommendation Method Evaluation (Precision@K, Recall@K, MAP@K, RMSE)", download_filename="recommender_evaluation.csv", key_prefix="rec_eval_tbl")
        c1, c2 = st.columns(2)
        with c1:
            render_bar_chart(
                eval_df,
                x="Method",
                y="MAP@5",
                title="MAP@5 Comparison Across Methods",
                text_auto=".4f",
                height=340,
                insight=f"Hybrid achieves the highest Mean Average Precision@5 ({hyb['MAP@5']:.4f}), ranking relevant held-out attractions closer to position #1.",
            )
        with c2:
            render_bar_chart(
                eval_df,
                x="Method",
                y="Recall@10",
                title="Recall@10 Comparison Across Methods",
                text_auto=".4f",
                height=340,
                insight=f"Hybrid recovers {hyb['Recall@10']*100:.1f}% of held-out liked attractions within top-10 suggestions across {int(hyb['Evaluated Users']):,} test users.",
            )

    with tab_cat:
        st.warning(
            "Transparency Notice: `Updated_Item.xlsx` contains 1,668 additional synthetic catalog attractions with **0 historical transactions**. "
            "They are shown here for catalog-discovery reference only and are NEVER presented as historically popular attractions."
        )
        ext_df = query_table("dim_catalog_extended")
        only_untransacted = st.checkbox("Show Catalog-Only Attractions (0 Historical Visits)", value=True, key="rec_ext_only")
        if only_untransacted:
            ext_df = ext_df[~ext_df["has_transactions"].astype(bool)]
        render_data_table(ext_df, title="Extended Attraction Catalog Reference", download_filename="extended_catalog.csv", searchable=True, key_prefix="rec_ext_tbl")
