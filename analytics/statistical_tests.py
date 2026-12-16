"""
Statistical Analysis Engine:
Descriptive statistics, distribution diagnostics, correlation analysis,
and hypothesis testing (Chi-Square, ANOVA / Kruskal-Wallis, t-test / Mann-Whitney U)
with assumption-aware test selection and practical business interpretations.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats


def compute_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics for key numerical metrics."""
    if df.empty:
        return pd.DataFrame()

    user_visits = df.groupby("UserId")["TransactionId"].count()
    attr_visits = df.groupby("AttractionId")["TransactionId"].count()

    targets = {
        "Transaction Rating (1-5)": df["Rating"].astype(float),
        "Visits per Tourist": user_visits.astype(float),
        "Visits per Attraction": attr_visits.astype(float),
        "Visit Month (1-12)": df["VisitMonth"].astype(float),
    }

    rows: List[Dict[str, Any]] = []
    for label, s in targets.items():
        s = s.dropna()
        if s.empty:
            continue
        mode_vals = s.mode()
        rows.append(
            {
                "Metric": label,
                "Count": int(len(s)),
                "Mean": round(float(s.mean()), 4),
                "Median": round(float(s.median()), 4),
                "Mode": round(float(mode_vals.iloc[0]), 4) if not mode_vals.empty else None,
                "Std Dev": round(float(s.std(ddof=1)), 4) if len(s) > 1 else 0.0,
                "Variance": round(float(s.var(ddof=1)), 4) if len(s) > 1 else 0.0,
                "Min": round(float(s.min()), 4),
                "Q1 (25%)": round(float(s.quantile(0.25)), 4),
                "Q3 (75%)": round(float(s.quantile(0.75)), 4),
                "P90 (90%)": round(float(s.quantile(0.90)), 4),
                "Max": round(float(s.max()), 4),
                "Skewness": round(float(s.skew()), 4) if len(s) > 2 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _cramers_v(contingency: pd.DataFrame, chi2_stat: float) -> float:
    n = contingency.to_numpy().sum()
    r, k = contingency.shape
    denom = max(min(r - 1, k - 1) * n, 1)
    return float(np.sqrt(chi2_stat / denom))


def run_hypothesis_tests(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Execute assumption-appropriate statistical tests on the filtered dataset."""
    if df.empty or len(df) < 30:
        return pd.DataFrame()

    results: List[Dict[str, Any]] = []

    # 1. Chi-square: VisitMode vs UserContinent
    ct_cont = pd.crosstab(df["UserContinent"], df["VisitModeName"])
    if ct_cont.shape[0] >= 2 and ct_cont.shape[1] >= 2:
        chi2, p_val, dof, expected = stats.chi2_contingency(ct_cont)
        low_exp = int((expected < 5).sum())
        cv = _cramers_v(ct_cont, chi2)
        results.append(
            {
                "Test": "Chi-Square Independence",
                "Research Question": "Is Visit Mode associated with Tourist Origin Continent?",
                "Null Hypothesis (H0)": "VisitMode and UserContinent are statistically independent.",
                "Alternative Hypothesis (H1)": "VisitMode proportions differ across UserContinent.",
                "Statistic": f"χ²({dof}) = {chi2:,.2f}",
                "P-Value": float(p_val),
                "Alpha": alpha,
                "Decision": "Reject H0 (Significant)" if p_val < alpha else "Fail to Reject H0",
                "Effect Size": f"Cramér's V = {cv:.4f}",
                "Assumptions / Notes": f"Cells with expected < 5: {low_exp}",
                "Practical Implication": (
                    "Origin continent meaningfully shifts travel party composition; segment marketing creatives by region."
                    if p_val < alpha
                    else "No statistically significant continent difference in visit modes under current filters."
                ),
            }
        )

    # 2. Chi-square: VisitMode vs AttractionType
    ct_type = pd.crosstab(df["AttractionType"], df["VisitModeName"])
    if ct_type.shape[0] >= 2 and ct_type.shape[1] >= 2:
        chi2, p_val, dof, expected = stats.chi2_contingency(ct_type)
        cv = _cramers_v(ct_type, chi2)
        results.append(
            {
                "Test": "Chi-Square Independence",
                "Research Question": "Do Visit Modes differ across Attraction Categories?",
                "Null Hypothesis (H0)": "VisitMode and AttractionType are independent.",
                "Alternative Hypothesis (H1)": "Attraction category preferences depend on VisitMode.",
                "Statistic": f"χ²({dof}) = {chi2:,.2f}",
                "P-Value": float(p_val),
                "Alpha": alpha,
                "Decision": "Reject H0 (Significant)" if p_val < alpha else "Fail to Reject H0",
                "Effect Size": f"Cramér's V = {cv:.4f}",
                "Assumptions / Notes": f"Matrix {ct_type.shape[0]}x{ct_type.shape[1]}; ordinal/count data",
                "Practical Implication": (
                    "Tailor attraction recommendations and packages by traveler mode (e.g., Family vs Couples vs Solo)."
                    if p_val < alpha
                    else "Visit modes show similar category splits in this subset."
                ),
            }
        )

    # 3. Group rating comparison across VisitMode (Kruskal-Wallis primary due to 1-5 ordinal skew + ANOVA reference)
    mode_groups = [g["Rating"].values for _, g in df.groupby("VisitModeName") if len(g) >= 5]
    if len(mode_groups) >= 2:
        kw_stat, kw_p = stats.kruskal(*mode_groups)
        f_stat, f_p = stats.f_oneway(*mode_groups)
        n_total = sum(len(g) for g in mode_groups)
        eps_sq = float((kw_stat - len(mode_groups) + 1) / max(n_total - len(mode_groups), 1))
        results.append(
            {
                "Test": "Kruskal-Wallis H (Ordinal) + One-Way ANOVA",
                "Research Question": "Do Attraction Ratings differ across Visit Modes?",
                "Null Hypothesis (H0)": "All VisitModes share the same rating distribution.",
                "Alternative Hypothesis (H1)": "At least one VisitMode has a different rating distribution.",
                "Statistic": f"H = {kw_stat:,.2f} (F = {f_stat:,.2f})",
                "P-Value": float(kw_p),
                "Alpha": alpha,
                "Decision": "Reject H0 (Significant)" if kw_p < alpha else "Fail to Reject H0",
                "Effect Size": f"ε² = {max(eps_sq, 0.0):.4f}",
                "Assumptions / Notes": f"Rating is 1-5 bounded ordinal (skewed), so non-parametric Kruskal-Wallis is primary (ANOVA p={f_p:.4g}).",
                "Practical Implication": (
                    "Satisfaction levels vary by travel mode; inspect lower-scoring mode-attraction pairs for targeted service improvements."
                    if kw_p < alpha
                    else "Ratings remain statistically consistent across travel modes."
                ),
            }
        )

    # 4. Group rating comparison across AttractionType
    type_groups = [g["Rating"].values for _, g in df.groupby("AttractionType") if len(g) >= 10]
    if len(type_groups) >= 2:
        kw_stat, kw_p = stats.kruskal(*type_groups)
        n_total = sum(len(g) for g in type_groups)
        eps_sq = float((kw_stat - len(type_groups) + 1) / max(n_total - len(type_groups), 1))
        results.append(
            {
                "Test": "Kruskal-Wallis H",
                "Research Question": "Do Ratings differ significantly across Attraction Categories?",
                "Null Hypothesis (H0)": "Rating distributions are equal across all AttractionTypes.",
                "Alternative Hypothesis (H1)": "At least one AttractionType differs in rating distribution.",
                "Statistic": f"H = {kw_stat:,.2f}",
                "P-Value": float(kw_p),
                "Alpha": alpha,
                "Decision": "Reject H0 (Significant)" if kw_p < alpha else "Fail to Reject H0",
                "Effect Size": f"ε² = {max(eps_sq, 0.0):.4f}",
                "Assumptions / Notes": f"{len(type_groups)} categories with n>=10; non-parametric ordinal test.",
                "Practical Implication": (
                    "Category quality differs significantly; prioritize upgrades in consistently lower-rated categories."
                    if kw_p < alpha
                    else "All categories exhibit comparable rating distributions."
                ),
            }
        )

    # 5. Mann-Whitney U + Welch t-test: Repeat Visitors vs Single-Visit Visitors Rating
    rep_mask = df["is_repeat_user"].astype(bool)
    rep_ratings = df.loc[rep_mask, "Rating"].values
    single_ratings = df.loc[~rep_mask, "Rating"].values
    if len(rep_ratings) >= 20 and len(single_ratings) >= 20:
        u_stat, u_p = stats.mannwhitneyu(rep_ratings, single_ratings, alternative="two-sided")
        t_stat, t_p = stats.ttest_ind(rep_ratings, single_ratings, equal_var=False)
        r_rb = float(1 - (2 * u_stat) / (len(rep_ratings) * len(single_ratings)))
        results.append(
            {
                "Test": "Mann-Whitney U + Welch t-test",
                "Research Question": "Do Repeat Tourists rate differently than Single-Visit Tourists?",
                "Null Hypothesis (H0)": "Repeat and single-visit tourists have identical rating distributions.",
                "Alternative Hypothesis (H1)": "Repeat and single-visit tourists differ in ratings.",
                "Statistic": f"U = {u_stat:,.0f} (t = {t_stat:,.2f})",
                "P-Value": float(u_p),
                "Alpha": alpha,
                "Decision": "Reject H0 (Significant)" if u_p < alpha else "Fail to Reject H0",
                "Effect Size": f"Rank-biserial r = {abs(r_rb):.4f}",
                "Assumptions / Notes": f"Repeat mean={np.mean(rep_ratings):.3f}, Single mean={np.mean(single_ratings):.3f} (Welch p={t_p:.4g}).",
                "Practical Implication": (
                    "Repeat tourists exhibit a measurable difference in satisfaction; leverage engaged repeaters as advocates or address friction."
                    if u_p < alpha
                    else "Repeat and first-time visitors report statistically similar satisfaction."
                ),
            }
        )

    # 6. Pre-COVID vs COVID-period (2020-2022) Ratings
    cov_mask = df["is_covid_period"].astype(bool)
    pre_c = df.loc[~cov_mask, "Rating"].values
    cov_c = df.loc[cov_mask, "Rating"].values
    if len(pre_c) >= 20 and len(cov_c) >= 20:
        u_stat, u_p = stats.mannwhitneyu(pre_c, cov_c, alternative="two-sided")
        results.append(
            {
                "Test": "Mann-Whitney U",
                "Research Question": "Did tourist ratings shift during COVID-19 years (2020-2022) vs pre-2020?",
                "Null Hypothesis (H0)": "Rating distributions pre-2020 and 2020-2022 are equal.",
                "Alternative Hypothesis (H1)": "Ratings shifted during 2020-2022.",
                "Statistic": f"U = {u_stat:,.0f}",
                "P-Value": float(u_p),
                "Alpha": alpha,
                "Decision": "Reject H0 (Significant)" if u_p < alpha else "Fail to Reject H0",
                "Effect Size": f"ΔMean = {np.mean(cov_c) - np.mean(pre_c):+.3f}",
                "Assumptions / Notes": f"Pre-2020 n={len(pre_c):,} (mean {np.mean(pre_c):.3f}); 2020-22 n={len(cov_c):,} (mean {np.mean(cov_c):.3f}).",
                "Practical Implication": (
                    "Satisfaction changed during the COVID-19 shock; separate pandemic years when benchmarking long-term quality."
                    if u_p < alpha
                    else "Despite severe volume decline in 2020-2022, visitor rating sentiment remained stable."
                ),
            }
        )

    # 7. Spearman & Pearson Correlation: Attraction Visit Volume vs Mean Rating
    attr_agg = df.groupby("AttractionId").agg(visits=("TransactionId", "count"), mean_rating=("Rating", "mean"))
    if len(attr_agg) >= 5:
        rho, sp_p = stats.spearmanr(attr_agg["visits"], attr_agg["mean_rating"])
        r_p, pe_p = stats.pearsonr(attr_agg["visits"], attr_agg["mean_rating"])
        results.append(
            {
                "Test": "Spearman ρ & Pearson r",
                "Research Question": "Is Attraction Popularity (Visit Volume) correlated with Average Rating?",
                "Null Hypothesis (H0)": "No monotonic/linear correlation between visit count and average rating (ρ = 0).",
                "Alternative Hypothesis (H1)": "Visit volume and average rating are correlated (ρ ≠ 0).",
                "Statistic": f"ρ = {rho:.4f} (r = {r_p:.4f})",
                "P-Value": float(sp_p),
                "Alpha": alpha,
                "Decision": "Reject H0 (Significant)" if sp_p < alpha else "Fail to Reject H0",
                "Effect Size": f"ρ² = {rho**2:.4f}",
                "Assumptions / Notes": f"Computed across n={len(attr_agg)} attractions (Pearson p={pe_p:.4g}).",
                "Practical Implication": (
                    "Popularity and rating move together; however, correlation does not imply causation."
                    if sp_p < alpha
                    else "High visit count does not guarantee higher satisfaction — high-volume attractions still need quality monitoring."
                ),
            }
        )

    return pd.DataFrame(results)
