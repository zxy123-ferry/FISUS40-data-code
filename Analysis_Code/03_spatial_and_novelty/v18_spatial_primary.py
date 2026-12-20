from __future__ import annotations
import os

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t, wilcoxon
from statsmodels.stats.multitest import multipletests


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/revision_v17_novelty_20261125"))
V17 = ROOT / "package_taxonomy_v4_20261126_final"
V18 = ROOT / "v18_stats_bridge_20261126"
OUT = V18 / "analysis"
SPOTS = V17 / "analysis" / "four_state_spatial_spot_assignments.tsv.gz"
GEE = V17 / "analysis" / "four_state_spatial_GEE.tsv"

STATES = ["G+C+", "G+C-", "G-C+", "G-C-"]
THRESHOLDS = [-0.50, -0.25, 0.00, 0.25, 0.50]
COVARIATES = [
    "FOXM1_signature",
    "Epi",
    "plasma",
    "chief",
    "CAF",
    "myeloid",
    "T_cell",
    "TLS",
]


def classify(frame: pd.DataFrame, threshold: float) -> pd.Series:
    return pd.Series(
        np.select(
            [
                frame["G"].gt(threshold) & frame["C"].gt(threshold),
                frame["G"].gt(threshold) & frame["C"].le(threshold),
                frame["G"].le(threshold) & frame["C"].gt(threshold),
            ],
            ["G+C+", "G+C-", "G-C+"],
            default="G-C-",
        ),
        index=frame.index,
        name="state",
    )


def bootstrap_interval(
    values: np.ndarray,
    rng: np.random.Generator,
    replicates: int = 10000,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        return np.nan, np.nan, np.nan
    draws = rng.choice(values, size=(replicates, len(values)), replace=True)
    means = draws.mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(
        np.quantile(means, 0.975)
    )


def donor_icc(frame: pd.DataFrame, value: str) -> dict[str, float]:
    data = frame[["donor", value]].dropna().copy()
    if data["donor"].nunique() < 3:
        return {
            "n_spots": len(data),
            "n_donors": data["donor"].nunique(),
            "icc_donor": np.nan,
            "mean_spots_per_donor": np.nan,
            "design_effect": np.nan,
            "effective_n": np.nan,
        }
    grand_mean = float(data[value].mean())
    donor_means = data.groupby("donor")[value].mean()
    donor_sizes = data.groupby("donor")[value].size()
    ss_between = float(
        (donor_sizes * (donor_means - grand_mean) ** 2).sum()
    )
    within = data[value] - data["donor"].map(donor_means)
    ss_within = float((within**2).sum())
    n_spots = len(data)
    n_donors = int(data["donor"].nunique())
    df_between = n_donors - 1
    df_within = n_spots - n_donors
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    balanced_cluster_size = (
        n_spots - float((donor_sizes**2).sum()) / n_spots
    ) / df_between
    denominator = (
        ms_between + (balanced_cluster_size - 1) * ms_within
    )
    icc = (
        (ms_between - ms_within) / denominator
        if denominator > 0
        else np.nan
    )
    icc = max(0.0, float(icc)) if np.isfinite(icc) else icc
    mean_cluster_size = n_spots / n_donors
    design_effect = 1 + (mean_cluster_size - 1) * icc if np.isfinite(icc) else np.nan
    effective_n = n_spots / design_effect if design_effect > 0 else np.nan
    return {
        "n_spots": n_spots,
        "n_donors": n_donors,
        "icc_donor": icc,
        "mean_spots_per_donor": mean_cluster_size,
        "design_effect": design_effect,
        "effective_n": effective_n,
    }


def state_effects(spots: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for threshold in THRESHOLDS:
        frame = spots.copy()
        frame["state"] = classify(frame, threshold)
        for cohort, cohort_frame in frame.groupby("cohort"):
            counts = cohort_frame["state"].value_counts()
            for comparison in ["G+C-", "G-C+", "G-C-"]:
                donor_values = []
                donor_details = []
                for donor, donor_frame in cohort_frame.groupby("donor"):
                    target = donor_frame.loc[
                        donor_frame["state"].eq("G+C+"), "FISUS40"
                    ]
                    reference = donor_frame.loc[
                        donor_frame["state"].eq(comparison), "FISUS40"
                    ]
                    if len(target) < 10 or len(reference) < 10:
                        continue
                    difference = float(target.mean() - reference.mean())
                    donor_values.append(difference)
                    donor_details.append(
                        {
                            "donor": donor,
                            "n_target": len(target),
                            "n_reference": len(reference),
                            "difference": difference,
                        }
                    )
                values = np.asarray(donor_values, dtype=float)
                mean_difference, ci_low, ci_high = bootstrap_interval(values, rng)
                sd = values.std(ddof=1) if len(values) > 1 else np.nan
                row = {
                    "threshold": threshold,
                    "cohort": cohort,
                    "comparison": f"G+C+_minus_{comparison}",
                    "n_spots": len(cohort_frame),
                    "n_donors_total": cohort_frame["donor"].nunique(),
                    "n_donors_tested": len(values),
                    "n_positive": int((values > 0).sum()),
                    "mean_donor_difference": mean_difference,
                    "median_donor_difference": float(np.median(values))
                    if len(values)
                    else np.nan,
                    "bootstrap_ci_low": ci_low,
                    "bootstrap_ci_high": ci_high,
                    "standardized_difference": mean_difference / sd
                    if np.isfinite(sd) and sd > 0
                    else np.nan,
                    "wilcoxon_p": float(
                        wilcoxon(values, alternative="two-sided").pvalue
                    )
                    if len(values) >= 3 and np.any(values != 0)
                    else np.nan,
                    **{
                        f"n_state_{state}": int(counts.get(state, 0))
                        for state in STATES
                    },
                }
                rows.append(row)
    result = pd.DataFrame(rows)
    result["wilcoxon_FDR"] = np.nan
    for threshold, index in result.groupby("threshold").groups.items():
        pvalues = result.loc[index, "wilcoxon_p"].fillna(1.0)
        result.loc[index, "wilcoxon_FDR"] = multipletests(
            pvalues, method="fdr_bh"
        )[1]
    return result


def continuous_model(frame: pd.DataFrame, cohort: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = frame.copy()
    columns = ["FISUS40", "G", "C", *COVARIATES]
    for column in columns:
        values = data[column].astype(float)
        data[column] = (values - values.mean()) / values.std(ddof=0)
    data["GxC"] = data["G"] * data["C"]

    # Scores were standardized within section. Demeaning each variable within
    # section gives a within-section model while retaining donor-level clustering.
    model_columns = ["FISUS40", "G", "C", "GxC", *COVARIATES]
    for column in model_columns:
        data[column] = data[column] - data.groupby("section")[column].transform(
            "mean"
        )

    base_x = sm.add_constant(data[["G", "C", *COVARIATES]], has_constant="add")
    interaction_x = sm.add_constant(
        data[["G", "C", "GxC", *COVARIATES]], has_constant="add"
    )
    base = sm.OLS(data["FISUS40"], base_x).fit(
        cov_type="cluster", cov_kwds={"groups": data["donor"]}
    )
    full = sm.OLS(data["FISUS40"], interaction_x).fit(
        cov_type="cluster", cov_kwds={"groups": data["donor"]}
    )
    df_resid_clusters = max(data["donor"].nunique() - 1, 1)
    critical = t.ppf(0.975, df_resid_clusters)
    rows = []
    for term in ["G", "C", "GxC"]:
        estimate = float(full.params[term])
        se = float(full.bse[term])
        rows.append(
            {
                "cohort": cohort,
                "model": "within_section_donor_cluster",
                "term": term,
                "estimate": estimate,
                "cluster_robust_se": se,
                "ci_low_cluster_t": estimate - critical * se,
                "ci_high_cluster_t": estimate + critical * se,
                "p_cluster_t": float(
                    2 * t.sf(abs(estimate / se), df_resid_clusters)
                )
                if se > 0
                else np.nan,
                "n_spots": len(data),
                "n_donors": data["donor"].nunique(),
                "base_r2": float(base.rsquared),
                "interaction_r2": float(full.rsquared),
                "delta_r2_interaction": float(full.rsquared - base.rsquared),
            }
        )
    return pd.DataFrame(rows), data[
        ["cohort", "section", "donor", "FISUS40", "G", "C", "GxC"]
    ]


def corrected_gee_sensitivity() -> pd.DataFrame:
    table = pd.read_csv(GEE, sep="\t")
    table = table.loc[table["n_donors"].gt(0)].copy()
    rows = []
    for _, row in table.iterrows():
        if not np.isfinite(row.get("OR_per_SD", np.nan)):
            continue
        log_or = math.log(row["OR_per_SD"])
        log_low = math.log(row["ci_low"])
        log_high = math.log(row["ci_high"])
        se = (log_high - log_low) / (2 * 1.959963984540054)
        df = max(int(row["n_donors"]) - 1, 1)
        critical = t.ppf(0.975, df)
        rows.append(
            {
                **row.to_dict(),
                "small_sample_p_cluster_t": float(
                    2 * t.sf(abs(log_or / se), df)
                )
                if se > 0
                else np.nan,
                "small_sample_ci_low_cluster_t": math.exp(log_or - critical * se),
                "small_sample_ci_high_cluster_t": math.exp(log_or + critical * se),
                "correction": "normal-to-cluster-t sensitivity",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spots = pd.read_csv(SPOTS, sep="\t")
    rng = np.random.default_rng(20261126)

    icc_rows = []
    for cohort, frame in spots.groupby("cohort"):
        for value in ["FISUS40", "full_residual_K", "G", "C"]:
            icc_rows.append(
                {
                    "cohort": cohort,
                    "value": value,
                    **donor_icc(frame, value),
                }
            )
        binary = frame.assign(
            **{"state_G+C+": frame["four_state"].eq("G+C+").astype(float)}
        )
        icc_rows.append(
            {
                "cohort": cohort,
                "value": "state_G+C+",
                **donor_icc(binary, "state_G+C+"),
            }
        )
    icc = pd.DataFrame(icc_rows)
    icc.to_csv(OUT / "v18_donor_icc_design_effect.tsv", sep="\t", index=False)

    threshold_results = state_effects(spots, rng)
    threshold_results.to_csv(
        OUT / "v18_threshold_sensitivity.tsv", sep="\t", index=False
    )

    primary = threshold_results.loc[
        threshold_results["threshold"].eq(0.0)
        & threshold_results["n_donors_tested"].ge(3)
    ].copy()
    primary.to_csv(
        OUT / "v18_spatial_donor_primary.tsv", sep="\t", index=False
    )

    continuous = []
    for cohort, frame in spots.groupby("cohort"):
        result, _ = continuous_model(frame, cohort)
        continuous.append(result)
    continuous = pd.concat(continuous, ignore_index=True)
    continuous.to_csv(
        OUT / "v18_continuous_gxc_model.tsv", sep="\t", index=False
    )

    gee_sensitivity = corrected_gee_sensitivity()
    gee_sensitivity.to_csv(
        OUT / "v18_gee_small_sample_sensitivity.tsv", sep="\t", index=False
    )

    summary = {
        "spatial_cohorts": spots["cohort"].unique().tolist(),
        "thresholds": THRESHOLDS,
        "primary_threshold": 0.0,
        "bootstrap_replicates": 10000,
        "icc_rows": len(icc),
        "threshold_rows": len(threshold_results),
        "continuous_rows": len(continuous),
        "gee_sensitivity_rows": len(gee_sensitivity),
    }
    (OUT / "v18_spatial_primary_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print("\nPrimary donor effects:")
    print(primary.to_string(index=False))
    print("\nContinuous model:")
    print(continuous.to_string(index=False))


if __name__ == "__main__":
    main()
