from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind


ROOT = Path(fr"{os.environ['USERPROFILE']}\Desktop\outputs\advanced_drylab_20261125")
SOURCE = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\revision_v14_20261124"
    r"\analysis\GSE197571_FOXM1_axis_sample_scores.tsv"
)
OUT = ROOT / "analysis"


def hedges_g(case: np.ndarray, control: np.ndarray) -> float:
    n1, n0 = len(case), len(control)
    pooled = (
        ((n1 - 1) * np.var(case, ddof=1))
        + ((n0 - 1) * np.var(control, ddof=1))
    ) / (n1 + n0 - 2)
    correction = 1 - 3 / (4 * (n1 + n0) - 9)
    return correction * (case.mean() - control.mean()) / np.sqrt(pooled)


def exact_permutation(case: np.ndarray, control: np.ndarray) -> float:
    values = np.concatenate([case, control])
    n_case = len(case)
    observed = case.mean() - control.mean()
    statistics = []
    for case_indices in combinations(range(len(values)), n_case):
        control_indices = [
            index for index in range(len(values)) if index not in case_indices
        ]
        statistics.append(
            values[list(case_indices)].mean() - values[control_indices].mean()
        )
    statistics = np.asarray(statistics)
    return float(np.mean(np.abs(statistics) >= abs(observed)))


def bootstrap_difference(
    case: np.ndarray,
    control: np.ndarray,
    iterations: int = 100_000,
    seed: int = 20261125,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(iterations)
    for index in range(iterations):
        case_draw = case[rng.integers(0, len(case), len(case))].mean()
        control_draw = control[rng.integers(0, len(control), len(control))].mean()
        draws[index] = case_draw - control_draw
    return (
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
        float(np.mean(draws < 0)),
    )


def contrast_row(
    sample_values: pd.DataFrame,
    name: str,
    case_ids: list[str],
    control_ids: list[str],
) -> dict[str, object]:
    case = sample_values.loc[case_ids, "branch_difference"].to_numpy()
    control = sample_values.loc[control_ids, "branch_difference"].to_numpy()
    ci_low, ci_high, probability_negative = bootstrap_difference(case, control)
    welch = ttest_ind(case, control, equal_var=False)
    mwu = mannwhitneyu(case, control, alternative="two-sided", method="exact")
    return {
        "contrast": name,
        "n_case": len(case),
        "n_control": len(control),
        "case_mean": float(case.mean()),
        "control_mean": float(control.mean()),
        "difference": float(case.mean() - control.mean()),
        "hedges_g": float(hedges_g(case, control)),
        "bootstrap_ci_low": ci_low,
        "bootstrap_ci_high": ci_high,
        "bootstrap_probability_difference_lt_zero": probability_negative,
        "exact_permutation_p": exact_permutation(case, control),
        "welch_p": float(welch.pvalue),
        "mann_whitney_exact_p": float(mwu.pvalue),
    }


def arm_row(
    sample_values: pd.DataFrame,
    arm: str,
    case_ids: list[str],
    control_ids: list[str],
) -> dict[str, object]:
    case = sample_values.loc[case_ids, arm].to_numpy()
    control = sample_values.loc[control_ids, arm].to_numpy()
    ci_low, ci_high, _ = bootstrap_difference(case, control)
    welch = ttest_ind(case, control, equal_var=False)
    return {
        "arm": arm,
        "n_case": len(case),
        "n_control": len(control),
        "case_mean": float(case.mean()),
        "control_mean": float(control.mean()),
        "difference": float(case.mean() - control.mean()),
        "hedges_g": float(hedges_g(case, control)),
        "bootstrap_ci_low": ci_low,
        "bootstrap_ci_high": ci_high,
        "welch_p": float(welch.pvalue),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(SOURCE, sep="\t")
    samples = frame.drop_duplicates("sample").set_index("sample")
    samples["branch_difference"] = samples["tf_arm"] - samples["metabolic_arm"]
    samples["group"] = np.select(
        [
            samples.index.str.startswith("Crisp"),
            samples.index.str.startswith("WT"),
            samples.index.str.startswith("Con"),
            samples.index.str.startswith("RNF112"),
        ],
        ["FOXM1_KO", "WT", "Con", "RNF112"],
        default="unknown",
    )
    samples.reset_index()[
        [
            "sample",
            "group",
            "tf_arm",
            "metabolic_arm",
            "branch_difference",
            "G_z",
            "C_z",
            "K_noaxis",
        ]
    ].to_csv(OUT / "BDI_sample_values.tsv", sep="\t", index=False)

    ko = ["Crisp_1", "Crisp_2", "Crisp_3"]
    wt = ["WT_1", "WT_2", "WT_3"]
    con = ["Con_1", "Con_2", "Con_3"]
    combined_controls = wt + con
    contrast_rows = [
        contrast_row(samples, "FOXM1_KO_vs_WT_plus_Con", ko, combined_controls),
        contrast_row(samples, "FOXM1_KO_vs_WT", ko, wt),
        contrast_row(samples, "FOXM1_KO_vs_Con", ko, con),
        contrast_row(samples, "WT_vs_Con_procedure_control", wt, con),
    ]
    contrasts = pd.DataFrame(contrast_rows)
    contrasts["FDR"] = np.nan
    mask = contrasts["contrast"].isin(
        ["FOXM1_KO_vs_WT_plus_Con", "FOXM1_KO_vs_WT", "FOXM1_KO_vs_Con"]
    )
    from statsmodels.stats.multitest import multipletests

    contrasts.loc[mask, "FDR"] = multipletests(
        contrasts.loc[mask, "exact_permutation_p"], method="fdr_bh"
    )[1]
    contrasts.to_csv(OUT / "BDI_contrasts.tsv", sep="\t", index=False)

    arm_rows = [
        arm_row(samples, "tf_arm", ko, combined_controls),
        arm_row(samples, "metabolic_arm", ko, combined_controls),
        arm_row(samples, "tf_arm", ko, wt),
        arm_row(samples, "metabolic_arm", ko, wt),
        arm_row(samples, "tf_arm", ko, con),
        arm_row(samples, "metabolic_arm", ko, con),
    ]
    pd.DataFrame(arm_rows).to_csv(
        OUT / "BDI_arm_specific_tests.tsv", sep="\t", index=False
    )

    primary = contrasts.iloc[0]
    tf = pd.DataFrame(arm_rows).iloc[0]
    metabolic = pd.DataFrame(arm_rows).iloc[1]
    report = f"""# Branch Dissociation Index (BDI) analysis

## Definition

`BDI = TF-arm score - metabolic-arm score`

The primary contrast compares three FOXM1-knockout samples with six controls
(three untreated WT and three control-virus samples). WT-versus-Con is reported
as a procedure-control contrast.

## Primary result

- FOXM1-KO BDI: {primary.case_mean:.3f}
- WT/Con combined BDI: {primary.control_mean:.3f}
- Difference: {primary.difference:.3f}
- Hedges g: {primary.hedges_g:.3f}
- Bootstrap 95% CI: {primary.bootstrap_ci_low:.3f} to {primary.bootstrap_ci_high:.3f}
- Exact permutation p: {primary.exact_permutation_p:.4f}
- Mann-Whitney exact p: {primary.mann_whitney_exact_p:.4f}

## Arm-specific direction

- TF arm difference: {tf.difference:.3f} (Welch p={tf.welch_p:.4g})
- Metabolic arm difference: {metabolic.difference:.3f} (Welch p={metabolic.welch_p:.4g})

The BDI supports directional dissociation. It should not be reported as
statistically significant metabolic-arm elevation on its own.
"""
    (ROOT / "reports" / "BDI_report.md").write_text(report, encoding="utf-8")
    print(contrasts.to_string(index=False))
    print(pd.DataFrame(arm_rows).to_string(index=False))


if __name__ == "__main__":
    main()
