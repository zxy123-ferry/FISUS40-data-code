from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr
from sklearn.model_selection import KFold
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.stats.multitest import multipletests


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
REGULATOR = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))
SOURCE = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1"))
OUT = ROOT / "analysis"
sys.path.insert(0, str(REGULATOR))
sys.path.insert(0, str(SOURCE / "scripts"))
import analyze_foxm1_signature as signature  # noqa: E402
import analysis_lib as ars  # noqa: E402


def module(expression_z: pd.DataFrame, genes: list[str]) -> pd.Series:
    present = [gene for gene in genes if gene in expression_z.index]
    return signature.zscore(expression_z.loc[present].mean(axis=0))


def residualize(values: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    design = add_constant(covariates, has_constant="add")
    return OLS(values, design).fit().resid


def partial_correlation(
    outcome: np.ndarray,
    predictor: np.ndarray,
    covariates: np.ndarray,
) -> float:
    return float(
        pearsonr(
            residualize(outcome, covariates),
            residualize(predictor, covariates),
        ).statistic
    )


def r_squared(outcome: np.ndarray, covariates: np.ndarray) -> float:
    design = add_constant(covariates, has_constant="add")
    return float(OLS(outcome, design).fit().rsquared)


def cv_incremental_r2(
    outcome: np.ndarray,
    predictor: np.ndarray,
    covariates: np.ndarray,
    seed: int,
) -> tuple[float, float]:
    base_scores = []
    full_scores = []
    repeats = 20
    folds = 5
    for repeat in range(repeats):
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed + repeat)
        for train, test in splitter.split(outcome):
            base_design = add_constant(covariates[train], has_constant="add")
            full_design = add_constant(
                np.column_stack([covariates[train], predictor[train]]),
                has_constant="add",
            )
            base_model = OLS(outcome[train], base_design).fit()
            full_model = OLS(outcome[train], full_design).fit()
            base_test = add_constant(covariates[test], has_constant="add")
            full_test = add_constant(
                np.column_stack([covariates[test], predictor[test]]),
                has_constant="add",
            )
            base_pred = base_model.predict(base_test)
            full_pred = full_model.predict(full_test)
            base_scores.append(
                1
                - np.sum((outcome[test] - base_pred) ** 2)
                / np.sum((outcome[test] - outcome[train].mean()) ** 2)
            )
            full_scores.append(
                1
                - np.sum((outcome[test] - full_pred) ** 2)
                / np.sum((outcome[test] - outcome[train].mean()) ** 2)
            )
    return float(np.mean(base_scores)), float(np.mean(full_scores))


def bootstrap_incremental(
    outcome: np.ndarray,
    predictor: np.ndarray,
    covariates: np.ndarray,
    iterations: int,
    seed: int,
) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    partial = []
    delta = []
    for _ in range(iterations):
        index = rng.integers(0, len(outcome), len(outcome))
        y = outcome[index]
        x = predictor[index]
        cov = covariates[index]
        partial.append(partial_correlation(y, x, cov))
        delta.append(r_squared(y, np.column_stack([cov, x])) - r_squared(y, cov))
    return (
        float(np.quantile(partial, 0.025)),
        float(np.quantile(partial, 0.975)),
        float(np.quantile(delta, 0.025)),
        float(np.quantile(delta, 0.975)),
    )


def random_effects(effects: np.ndarray, variances: np.ndarray) -> dict[str, float]:
    from scipy.stats import t

    effects = np.asarray(effects)
    variances = np.asarray(variances)
    fixed_weights = 1 / variances
    fixed_mean = np.sum(fixed_weights * effects) / np.sum(fixed_weights)
    q = np.sum(fixed_weights * (effects - fixed_mean) ** 2)
    denominator = np.sum(fixed_weights) - np.sum(fixed_weights**2) / np.sum(
        fixed_weights
    )
    tau2 = max(0.0, (q - (len(effects) - 1)) / denominator)
    weights = 1 / (variances + tau2)
    estimate = np.sum(weights * effects) / np.sum(weights)
    se = np.sqrt(1 / np.sum(weights))
    hksj_se = np.sqrt(
        np.sum(weights * (effects - estimate) ** 2)
        / ((len(effects) - 1) * np.sum(weights))
    )
    critical = t.ppf(0.975, len(effects) - 1)
    return {
        "k_cohorts": len(effects),
        "estimate": float(estimate),
        "ci_low": float(estimate - critical * hksj_se),
        "ci_high": float(estimate + critical * hksj_se),
        "p_value": float(2 * t.sf(abs(estimate / hksj_se), len(effects) - 1)),
        "I2": float(max(0.0, (q - (len(effects) - 1)) / q)) if q > 0 else 0.0,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gene_sets = ars.read_gmt()
    signatures = pd.read_csv(
        REGULATOR / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    )
    signature_genes = signatures[
        signatures["signature"].eq("FOXM1_activity_primary")
    ]["gene"].tolist()
    summary_rows = []
    sample_tables = []
    for cohort_index, cohort in enumerate(signature.BULK_COHORTS):
        expression = signature.load_expression(
            signature.PROCESSED / f"{cohort}_gene_expression.csv.gz"
        )
        z = ars.zscore_rows(expression)
        present = [gene for gene in signature_genes if gene in z.index]
        foxm1_signature = signature.zscore(z.loc[present].mean(axis=0))
        e2f = module(z, gene_sets["E2F Targets"])
        g2m = module(z, gene_sets["G2-M Checkpoint"])
        myc = module(z, gene_sets["Myc Targets V1"])
        proliferation = (e2f + g2m) / 2
        epithelial = module(
            z, ["EPCAM", "KRT7", "KRT8", "KRT18", "KRT19"]
        )
        excluded = set(signature_genes) | signature.AXIS_GENES
        g_hold = module(
            z,
            [gene for gene in gene_sets["Glycolysis"] if gene not in excluded],
        )
        c_hold = module(
            z,
            [gene for gene in gene_sets["CELL_CYCLE"] if gene not in excluded],
        )
        k_hold = np.minimum(g_hold, c_hold)
        frame = pd.DataFrame(
            {
                "sample": expression.columns,
                "cohort": cohort,
                "FOXM1_signature": foxm1_signature.to_numpy(),
                "E2F": e2f.to_numpy(),
                "G2M": g2m.to_numpy(),
                "MYC": myc.to_numpy(),
                "proliferation": proliferation.to_numpy(),
                "Epi": epithelial.to_numpy(),
                "K_hold": k_hold.to_numpy(),
            }
        )
        sample_tables.append(frame)
        y = frame["K_hold"].to_numpy()
        x = frame["FOXM1_signature"].to_numpy()
        cov = frame[["E2F", "MYC", "Epi"]].to_numpy()
        partial = partial_correlation(y, x, cov)
        base_r2 = r_squared(y, cov)
        full_r2 = r_squared(y, np.column_stack([cov, x]))
        cv_base, cv_full = cv_incremental_r2(y, x, cov, 1000 + cohort_index)
        ci_low, ci_high, delta_low, delta_high = bootstrap_incremental(
            y, x, cov, 1000, 2000 + cohort_index
        )
        summary_rows.append(
            {
                "cohort": cohort,
                "n": len(frame),
                "partial_rho": partial,
                "partial_ci_low": ci_low,
                "partial_ci_high": ci_high,
                "base_r2": base_r2,
                "full_r2": full_r2,
                "delta_r2": full_r2 - base_r2,
                "delta_r2_ci_low": delta_low,
                "delta_r2_ci_high": delta_high,
                "cv_base_r2": cv_base,
                "cv_full_r2": cv_full,
                "cv_delta_r2": cv_full - cv_base,
            }
        )
    samples = pd.concat(sample_tables, ignore_index=True)
    samples.to_csv(OUT / "FOXM1_incremental_sample_scores.tsv", sep="\t", index=False)
    summary = pd.DataFrame(summary_rows)
    from scipy.stats import t as t_distribution

    partial_t = summary["partial_rho"] * np.sqrt(
        (summary["n"] - 4) / np.clip(1 - summary["partial_rho"] ** 2, 1e-9, None)
    )
    summary["partial_p"] = 2 * t_distribution.sf(
        partial_t.abs(), summary["n"] - 4
    )
    summary["partial_FDR"] = multipletests(summary["partial_p"], method="fdr_bh")[1]
    summary.to_csv(OUT / "FOXM1_incremental_cohort_results.tsv", sep="\t", index=False)
    partial_meta = random_effects(
        np.arctanh(summary["partial_rho"].clip(-0.999, 0.999)).to_numpy(),
        (1 / (summary["n"] - 3)).to_numpy(),
    )
    delta_meta = random_effects(
        summary["delta_r2"].to_numpy(),
        ((summary["delta_r2_ci_high"] - summary["delta_r2_ci_low"]) / 3.92) ** 2,
    )
    cv_meta = random_effects(
        summary["cv_delta_r2"].to_numpy(),
        np.full(len(summary), max(summary["cv_delta_r2"].var(ddof=1), 1e-6)),
    )
    meta = pd.DataFrame(
        [
            {
                "metric": "partial_rho",
                "estimate": np.tanh(partial_meta["estimate"]),
                "ci_low": np.tanh(partial_meta["ci_low"]),
                "ci_high": np.tanh(partial_meta["ci_high"]),
                "p_value": partial_meta["p_value"],
                "I2": partial_meta["I2"],
                "k_cohorts": partial_meta["k_cohorts"],
            },
            {"metric": "delta_r2", **delta_meta},
            {"metric": "cv_delta_r2", **cv_meta},
        ]
    )
    meta.to_csv(OUT / "FOXM1_incremental_meta.tsv", sep="\t", index=False)
    print(summary.to_string(index=False))
    print(meta.to_string(index=False))


if __name__ == "__main__":
    main()
