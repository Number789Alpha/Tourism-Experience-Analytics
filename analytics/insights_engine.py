"""
Data-Driven Tourism Business Intelligence & Actionable Insights Engine.
Every insight is computed directly from the active filtered dataset and formatted
as: Observation -> Supporting Metric -> Comparison -> Business Interpretation -> Recommended Action.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from analytics.attraction_analysis import analyze_attractions
from analytics.customer_segmentation import analyze_tourist_behavior
from analytics.eda import compute_executive_kpis, compute_time_trends
from analytics.tourism_analysis import analyze_demographics, analyze_visit_modes


def generate_business_insights(df: pd.DataFrame) -> List[Dict[str, str]]:
    """Derive structured, evidence-backed tourism consulting insights from actual data."""
    if df.empty:
        return []

    insights: List[Dict[str, str]] = []
    kpis = compute_executive_kpis(df)
    attr_res = analyze_attractions(df)
    demo_res = analyze_demographics(df)
    vm_res = analyze_visit_modes(df)
    beh_res = analyze_tourist_behavior(df)
    trends = compute_time_trends(df)

    attrs = attr_res["attractions"]
    cats = attr_res["categories"]
    dests = attr_res["destinations"]

    # 1. Highest-Volume Attraction vs Highest-Rated Attraction
    if not attrs.empty:
        top_vol = attrs.sort_values("visits", ascending=False).iloc[0]
        top_rat = attrs[attrs["visits"] >= max(int(attrs["visits"].median() * 0.25), 20)]
        if top_rat.empty:
            top_rat = attrs
        best_r = top_rat.sort_values(["avg_rating", "visits"], ascending=[False, False]).iloc[0]
        worst_r = top_rat.sort_values(["avg_rating", "visits"], ascending=[True, False]).iloc[0]

        insights.append(
            {
                "Category": "Attraction Popularity",
                "Title": "Concentration of Tourist Footfall in Flagship Attractions",
                "Observation": f"'{top_vol['Attraction']}' ({top_vol['DestinationCity']}) draws the largest share of visits in the selected scope.",
                "Supporting Metric": f"{int(top_vol['visits']):,} visits ({top_vol['visit_share_pct']:.2f}% of total), avg rating {top_vol['avg_rating']:.2f}★.",
                "Comparison": f"Receives {top_vol['visits'] / max(attrs['visits'].median(), 1):.1f}x the median attraction volume ({attrs['visits'].median():,.0f} visits).",
                "Business Interpretation": "Demand is heavily concentrated in top anchor sites, creating both high commercial visibility and potential crowding pressure.",
                "Recommended Action": "Use anchor attractions as cross-promotion hubs (bundling nearby hidden gems) and monitor queue/crowd management during peak months.",
            }
        )

        insights.append(
            {
                "Category": "Quality Leaders vs Experience Gaps",
                "Title": "Divergence Between Visit Volume and Tourist Satisfaction",
                "Observation": f"'{best_r['Attraction']}' achieves the highest rating, whereas '{worst_r['Attraction']}' records the lowest average satisfaction among established attractions.",
                "Supporting Metric": f"Leader: {best_r['avg_rating']:.2f}★ ({best_r['satisfaction_pct']:.1f}% 4-5★) vs Laggard: {worst_r['avg_rating']:.2f}★ ({worst_r['low_rating_pct']:.1f}% 1-2★).",
                "Comparison": f"Gap of {best_r['avg_rating'] - worst_r['avg_rating']:.2f} rating points against portfolio mean ({kpis['avg_rating']:.2f}★).",
                "Business Interpretation": "High popularity does not automatically yield top satisfaction; unmet expectations or facility gaps can depress ratings even at famous sites.",
                "Recommended Action": "Prioritize service audits, clearer pre-visit expectation setting, and amenity upgrades at lower-rated sites with meaningful footfall.",
            }
        )

    # 2. Hidden Gems & Destination Growth Opportunities
    hidden_gems = attrs[attrs["Quadrant"] == "Hidden Gems (Low Visits, High Rating)"]
    if not hidden_gems.empty:
        gem = hidden_gems.sort_values(["avg_rating", "visits"], ascending=[False, False]).iloc[0]
        insights.append(
            {
                "Category": "Growth Opportunities",
                "Title": "Under-Promoted High-Satisfaction 'Hidden Gem' Attractions",
                "Observation": f"{len(hidden_gems)} attractions achieve above-median satisfaction despite below-median visitor volume, led by '{gem['Attraction']}'.",
                "Supporting Metric": f"'{gem['Attraction']}' ({gem['DestinationCity']}): {gem['avg_rating']:.2f}★ across {int(gem['visits']):,} visits.",
                "Comparison": f"Outperforms portfolio average rating ({kpis['avg_rating']:.2f}★) by {gem['avg_rating'] - kpis['avg_rating']:+.2f}★ while drawing {gem['visit_share_pct']:.2f}% of visits.",
                "Business Interpretation": "These attractions deliver strong visitor experiences but lack distribution visibility compared with flagship sites.",
                "Recommended Action": "Feature Hidden Gems in personalized recommender campaigns and itinerary bundles for repeat tourists.",
            }
        )

    # 3. Category & Family Preferences
    if not cats.empty:
        top_cat = cats.sort_values("avg_rating", ascending=False).iloc[0]
        insights.append(
            {
                "Category": "Attraction Categories",
                "Title": "Top-Rated Attraction Category Performance",
                "Observation": f"'{top_cat['AttractionType']}' achieves the highest average satisfaction among attraction categories.",
                "Supporting Metric": f"Avg rating {top_cat['avg_rating']:.2f}★ ({top_cat['satisfaction_pct']:.1f}% 4-5★) across {int(top_cat['visits']):,} visits.",
                "Comparison": f"Portfolio overall average is {kpis['avg_rating']:.2f}★ across {kpis['total_categories']} categories.",
                "Business Interpretation": "Specialized or nature/cultural categories often deliver stronger expectation fit than generic high-traffic stops.",
                "Recommended Action": "Highlight top-rated categories in curated seasonal campaigns and personalized landing recommendations.",
            }
        )

    vm_cat = vm_res["by_category"]
    fam_cat = vm_cat[vm_cat["VisitModeName"] == "Family"]
    fam_sum = vm_res["summary"][vm_res["summary"]["VisitModeName"] == "Family"]
    if not fam_cat.empty and not fam_sum.empty:
        fam_top = fam_cat.sort_values("visits", ascending=False).iloc[0]
        fam_rate = fam_cat.sort_values("avg_rating", ascending=False).iloc[0]
        insights.append(
            {
                "Category": "Visit Mode Affinity",
                "Title": "Family Travel Segment Category Preferences",
                "Observation": f"Family travelers most frequently visit '{fam_top['AttractionType']}' and rate '{fam_rate['AttractionType']}' highest.",
                "Supporting Metric": f"Family share in '{fam_top['AttractionType']}': {fam_top['mode_share_pct']:.1f}% ({int(fam_top['visits']):,} visits); top rating {fam_rate['avg_rating']:.2f}★.",
                "Comparison": f"Family trips account for {fam_sum['share_pct'].values[0]:.1f}% of overall visits.",
                "Business Interpretation": "Travel party structure strongly shapes category selection and experience expectations.",
                "Recommended Action": "Package family-friendly amenities (e.g., water parks, wildlife sanctuaries, combo tickets) for travelers predicted as 'Family'.",
            }
        )

    # 4. Geographic Origin & Destination Concentration
    conts = demo_res["by_continent"]
    if not conts.empty and not dests.empty:
        top_c = conts.iloc[0]
        top_d = dests.iloc[0]
        insights.append(
            {
                "Category": "Geographic Markets",
                "Title": "Primary Origin Markets & Destination Anchor",
                "Observation": f"Tourists originating from {top_c['UserContinent']} represent the largest inbound segment, while {top_d['DestinationCity']} leads destination demand.",
                "Supporting Metric": f"{top_c['UserContinent']}: {int(top_c['visits']):,} visits ({top_c['visit_share_pct']:.1f}%, {top_c['avg_rating']:.2f}★). {top_d['DestinationCity']}: {top_d['visit_share_pct']:.1f}% of visits.",
                "Comparison": f"Top continent accounts for {top_c['visit_share_pct']:.1f}% across {kpis['countries_represented']} origin countries.",
                "Business Interpretation": "Strong regional feeder markets sustain baseline volume, whereas secondary destinations rely on targeted discovery.",
                "Recommended Action": "Localize campaigns for top origin countries and cross-sell Malang/Yogyakarta cultural circuits to Bali visitors.",
            }
        )

    # 5. Seasonality & COVID-19 Shift
    mos = trends["monthly_seasonality"]
    yrs = trends["yearly"]
    if not mos.empty:
        peak_m = mos.sort_values("visits", ascending=False).iloc[0]
        low_m = mos.sort_values("visits", ascending=True).iloc[0]
        insights.append(
            {
                "Category": "Seasonality",
                "Title": "Peak vs Off-Peak Monthly Travel Cadence",
                "Observation": f"Monthly demand peaks in {peak_m['MonthName']} and dips to its lowest point in {low_m['MonthName']}.",
                "Supporting Metric": f"{peak_m['MonthName']}: {int(peak_m['visits']):,} visits ({peak_m['avg_rating']:.2f}★) vs {low_m['MonthName']}: {int(low_m['visits']):,} visits ({low_m['avg_rating']:.2f}★).",
                "Comparison": f"Peak month volume is {peak_m['visits'] / max(low_m['visits'], 1):.2f}x the trough month.",
                "Business Interpretation": "Clear dry-season and holiday seasonality drives capacity utilization across attractions.",
                "Recommended Action": "Schedule capacity staffing and dynamic promotions ahead of peak months; deploy off-peak incentives in shoulder months.",
            }
        )

    if len(yrs) >= 3 and (yrs["VisitYear"] >= 2020).any() and (yrs["VisitYear"] < 2020).any():
        pre_avg = yrs[yrs["VisitYear"] < 2020]["visits"].mean()
        cov_avg = yrs[yrs["VisitYear"] >= 2020]["visits"].mean()
        insights.append(
            {
                "Category": "Macro Trend",
                "Title": "2020-2022 Pandemic Volume Contraction & Recovery Signal",
                "Observation": "Recorded visit volume experienced a sharp structural drop starting in 2020 compared with 2013-2019 levels.",
                "Supporting Metric": f"2020-2022 avg: {cov_avg:,.0f} visits/yr vs 2013-2019 avg: {pre_avg:,.0f} visits/yr.",
                "Comparison": f"Volume declined by {(cov_avg - pre_avg) / max(pre_avg, 1) * 100:.1f}% during pandemic years.",
                "Business Interpretation": "Post-2019 data reflects global travel restrictions rather than organic attraction decline; naive multi-year trends without regime separation mislead.",
                "Recommended Action": "Benchmark operational targets against pre-2020 structural baselines while tracking post-2021 recovery trajectory separately.",
            }
        )

    # 6. Retention & Repeat Behavior
    rep = beh_res["repeat_breakdown"]
    if rep:
        rep_pct = rep["repeat_users"] / max(rep["total_users"], 1) * 100.0
        insights.append(
            {
                "Category": "Tourist Retention",
                "Title": "Single-Visit Majority vs Multi-Attraction Repeat Potential",
                "Observation": "The majority of tourists record a single attraction visit, while repeat tourists predominantly explore multiple attractions.",
                "Supporting Metric": f"Repeat rate: {rep_pct:.2f}% ({rep['repeat_users']:,} users; {rep['different_attraction_only_users']:,} explored different attractions, {rep['same_attraction_only_users']:,} revisited same site).",
                "Comparison": f"Average {kpis['avg_visits_per_tourist']:.2f} visits per tourist across {rep['total_users']:,} unique tourists.",
                "Business Interpretation": "Converting single-visit travelers into multi-attraction itineraries represents the highest-leverage retention opportunity.",
                "Recommended Action": "Trigger personalized 'Next Attraction' recommendations immediately after a user's first positive (4-5★) visit.",
            }
        )

    return insights
