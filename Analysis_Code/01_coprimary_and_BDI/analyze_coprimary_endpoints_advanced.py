from __future__ import annotations
import os

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import t
from statsmodels.stats.multitest import multipletests


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
REGULATOR = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))
LEGACY = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/revision_v14_20261124/analysis"))
OUT = ROOT / "analysis"


def random_effects(effects: np.ndarray, variances: np.ndarray) -> dict[str, float]:
    k = len(effects)
    fixed_weights = 1 / variances
    fixed_mean = np.sum(fixed_weights * effects) / np.sum(fixed_weights)
    q = np.sum(fixed_weights * (effects - fixed_mean) ** 2)
    denominator = np.sum(fixed_weights) - np.sum(fixed_weights**2) / np.sum(
        fixed_weights
    )
    tau2 = max(0.0, (q - (k - 1)) / denominator) if denominator > 0 else 0.0
    weights = 1 / (variances + tau2)
    estimate = np.sum(weights * effects) / np.sum(weights)
    hksj_se = np.sqrt(
        np.sum(weights * (effects - estimate) ** 2)
        / ((k - 1) * np.sum(weights))
    )
    critical = t.ppf(0.975, k - 1)
    prediction_se = np.sqrt(tau2 + hksj_se**2)
    return {
        "k_cohorts": k,
        "estimate": float(estimate),
        "hksj_se": float(hksj_se),
        "ci_low": float(estimate - critical * hksj_se),
        "ci_high": float(estimate + critical * hksj_se),
        "p_value": float(2 * t.sf(abs(estimate / hksj_se), k - 1)),
        "I2": float(max(0.0, (q - (k - 1)) / q)) if q > 0 else 0.0,
        "tau2": float(tau2),
        "prediction_low": float(estimate - critical * prediction_se),
        "prediction_high": float(estimate + critical * prediction_se),
    }


def cohort_risk_difference(
    group: pd.DataFrame, iterations: int = 20_000, seed: int = 20261125
) -> dict[str, float]:
    normal = group["normal_double_high"].astype(bool).to_numpy()
    tumor = group["tumor_double_high"].astype(bool).to_numpy()
    difference = tumor.astype(float) - normal.astype(float)
    estimate = float(difference.mean())
    rng = np.random.default_rng(seed)
    null = np.empty(iterations)
    cohort = group["cohort"].iloc[0]
    for index in range(iterations):
        selected = rng.integers(0, len(group), len(group))
        null[index] = difference[selected].mean()
    return {
        "cohort": cohort,
        "n_pairs": len(group),
        "normal_fraction": float(normal.mean()),
        "tumor_fraction": float(tumor.mean()),
        "risk_difference": estimate,
        "bootstrap_se": float(null.std(ddof=1)),
        "bootstrap_ci_low": float(np.quantile(null, 0.025)),
        "bootstrap_ci_high": float(np.quantile(null, 0.975)),
        "normal_negative_tumor_positive": int(((~normal) & tumor).sum()),
        "normal_positive_tumor_negative": int((normal & (~tumor)).sum()),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(
        REGULATOR / "coprimary_analysis" / "paired_G_C_K_samples.tsv",
        sep="\t",
    )
    tests = pd.read_csv(
        REGULATOR / "coprimary_analysis" / "paired_G_C_K_tests.tsv",
        sep="\t",
    )
    meta = pd.read_csv(
        REGULATOR / "coprimary_analysis" / "paired_G_C_K_meta.tsv",
        sep="\t",
    ).set_index("trait")

    # 1. Primary endpoint multiplicity.
    multiplicity = pd.DataFrame(
        {
            "endpoint": ["G", "C"],
            "raw_p": [meta.loc["G_z", "p_value"], meta.loc["C_z", "p_value"]],
        }
    )
    multiplicity["bonferroni_threshold"] = 0.025
    multiplicity["sidak_threshold"] = 1 - (0.95 ** 0.5)
    multiplicity["bonferroni_pass"] = (
        multiplicity["raw_p"] < multiplicity["bonferroni_threshold"]
    )
    multiplicity["sidak_pass"] = (
        multiplicity["raw_p"] < multiplicity["sidak_threshold"]
    )
    multiplicity.to_csv(
        OUT / "co_primary_multiplicity.tsv", sep="\t", index=False
    )

    # 2. Reconcile the legacy 0.832 K estimate with the harmonized 0.788.
    legacy = pd.read_csv(
        LEGACY / "v10_primary_cohort_effects.tsv", sep="\t"
    ).set_index("cohort")
    harmonized = tests[tests["trait"].eq("K")].set_index("cohort")
    reconciliation_rows = []
    for cohort in legacy.index:
        reconciliation_rows.append(
            {
                "cohort": cohort,
                "legacy_K": legacy.loc[cohort, "effect"],
                "legacy_ci_low": legacy.loc[cohort, "ci_low"],
                "legacy_ci_high": legacy.loc[cohort, "ci_high"],
                "harmonized_K": harmonized.loc[cohort, "epithelial_adjusted_intercept"],
                "harmonized_ci_low": harmonized.loc[cohort, "adjusted_ci_low"],
                "harmonized_ci_high": harmonized.loc[cohort, "adjusted_ci_high"],
                "difference": (
                    harmonized.loc[cohort, "epithelial_adjusted_intercept"]
                    - legacy.loc[cohort, "effect"]
                ),
                "model_role": (
                    "primary: G/C/K share the identical epithelial covariate"
                    if cohort == "GSE214293"
                    else "primary replaces legacy cohort-specific epithelial score"
                ),
            }
        )
    reconciliation = pd.DataFrame(reconciliation_rows)
    reconciliation.to_csv(
        OUT / "K_estimator_reconciliation.tsv", sep="\t", index=False
    )

    # 3. Double-high risk difference with cohort random effects.
    risk = pd.DataFrame(
        [
            cohort_risk_difference(group)
            for _, group in pairs.groupby("cohort")
        ]
    )
    risk.to_csv(
        OUT / "double_high_absolute_risk_differences.tsv",
        sep="\t",
        index=False,
    )
    risk_meta = random_effects(
        risk["risk_difference"].to_numpy(),
        risk["bootstrap_se"].to_numpy() ** 2,
    )
    pd.DataFrame(
        [{"analysis": "six_cohort_random_effects_risk_difference", **risk_meta}]
    ).to_csv(OUT / "double_high_risk_difference_meta.tsv", sep="\t", index=False)

    # 4. Regression-to-mean / baseline-score adjustment.
    pairs["cohort"] = pd.Categorical(pairs["cohort"])
    baseline_rows = []
    for outcome, predictors in [
        ("delta_G_z", ["normal_G_z", "delta_Epi"]),
        ("delta_C_z", ["normal_C_z", "delta_Epi"]),
        ("delta_K", ["normal_G_z", "normal_C_z", "delta_Epi"]),
    ]:
        formula = f"{outcome} ~ " + " + ".join(predictors) + " + C(cohort)"
        model = smf.ols(formula, data=pairs).fit(cov_type="HC3")
        baseline_rows.append(
            {
                "outcome": outcome,
                "model": formula,
                "intercept": float(model.params["Intercept"]),
                "ci_low": float(model.conf_int().loc["Intercept", 0]),
                "ci_high": float(model.conf_int().loc["Intercept", 1]),
                "p_value": float(model.pvalues["Intercept"]),
                "r_squared": float(model.rsquared),
            }
        )
    pd.DataFrame(baseline_rows).to_csv(
        OUT / "double_high_baseline_continuous_models.tsv",
        sep="\t",
        index=False,
    )

    long_rows = []
    for _, row in pairs.iterrows():
        for tissue in ["normal", "tumor"]:
            long_rows.append(
                {
                    "pair": f"{row['cohort']}:{row['pair']}",
                    "cohort": row["cohort"],
                    "tissue": tissue,
                    "double_high": int(row[f"{tissue}_double_high"]),
                    "normal_G_z": row["normal_G_z"],
                    "normal_C_z": row["normal_C_z"],
                    "delta_Epi": row["delta_Epi"],
                    "tissue_numeric": int(tissue == "tumor"),
                }
            )
    long = pd.DataFrame(long_rows)
    gee = sm.GEE.from_formula(
        "double_high ~ tissue_numeric + normal_G_z + normal_C_z + delta_Epi + C(cohort)",
        groups="pair",
        data=long,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()
    gee_rows = []
    conf = gee.conf_int()
    for term in ["tissue_numeric", "normal_G_z", "normal_C_z", "delta_Epi"]:
        gee_rows.append(
            {
                "term": term,
                "log_odds": float(gee.params[term]),
                "odds_ratio": float(np.exp(gee.params[term])),
                "ci_low": float(np.exp(conf.loc[term, 0])),
                "ci_high": float(np.exp(conf.loc[term, 1])),
                "p_value": float(gee.pvalues[term]),
            }
        )
    gee_table = pd.DataFrame(gee_rows)
    gee_table.to_csv(
        OUT / "double_high_baseline_adjusted_GEE.tsv",
        sep="\t",
        index=False,
    )

    report = f"""# Co-primary endpoint and double-high robustness

## Primary model decision

The harmonized co-primary model is now primary because G, C and K use the same
six cohorts, the same pairs and the same epithelial covariate. Its adjusted K
estimate is {meta.loc['K', 'estimate']:.3f} (95% CI
{meta.loc['K', 'ci_low']:.3f}-{meta.loc['K', 'ci_high']:.3f}).

The legacy K estimate of 0.832 is retained only as a sensitivity result because
the epithelial-score construction differed from the G/C co-primary model.

## Multiplicity

With two co-primary endpoints, Bonferroni alpha is 0.025.

| Endpoint | P | Pass 0.025 |
|---|---:|---|
| Delta-G | {meta.loc['G_z', 'p_value']:.4g} | {meta.loc['G_z', 'p_value'] < 0.025} |
| Delta-C | {meta.loc['C_z', 'p_value']:.4g} | {meta.loc['C_z', 'p_value'] < 0.025} |

## Double-high risk difference

Random-effects absolute risk difference: {risk_meta['estimate']:.3f}
(95% HKSJ CI {risk_meta['ci_low']:.3f}-{risk_meta['ci_high']:.3f};
95% prediction interval {risk_meta['prediction_low']:.3f}-{risk_meta['prediction_high']:.3f};
p={risk_meta['p_value']:.4g}; I²={100*risk_meta['I2']:.1f}%).

## Baseline adjustment

- Tissue odds ratio after adjusting for baseline G, baseline C, delta-Epi and cohort:
  {gee_table.loc[gee_table.term.eq('tissue_numeric'), 'odds_ratio'].iloc[0]:.2f}
  (95% CI {gee_table.loc[gee_table.term.eq('tissue_numeric'), 'ci_low'].iloc[0]:.2f}-
  {gee_table.loc[gee_table.term.eq('tissue_numeric'), 'ci_high'].iloc[0]:.2f}).
- Continuous Delta-G, Delta-C and Delta-K models retained the intercept reported
  in `double_high_baseline_continuous_models.tsv`.
"""
    (ROOT / "reports" / "coprimary_robustness_report.md").write_text(
        report, encoding="utf-8"
    )
    print(multiplicity.to_string(index=False))
    print("risk meta", risk_meta)
    print(gee_table.to_string(index=False))


if __name__ == "__main__":
    main()
