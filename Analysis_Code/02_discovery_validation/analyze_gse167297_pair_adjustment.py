from __future__ import annotations
import os

from pathlib import Path

import pandas as pd
import statsmodels.api as sm


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
OUT = ROOT / "analysis"


def paired_adjusted(
    scores: pd.DataFrame,
    reference: str,
    case_layers: list[str],
) -> pd.DataFrame:
    frame = scores.reset_index(names="sample")
    frame["donor"] = frame["sample"].str.extract(r"_(Pt\d+)_", expand=False)
    frame["layer"] = frame["sample"].str.extract(
        r"_(Normal|Superficial|Deep)$",
        expand=False,
    )
    reference_scores = (
        frame[frame["layer"].eq(reference)]
        .set_index("donor")
        .drop(columns=["sample", "layer"])
    )
    case_scores = (
        frame[frame["layer"].isin(case_layers)]
        .groupby("donor")
        .mean(numeric_only=True)
    )
    common = reference_scores.index.intersection(case_scores.index)
    deltas = case_scores.loc[common] - reference_scores.loc[common]
    rows = []
    for metric in ["FOXM1_signature", "G", "C", "K_leave_signature_out"]:
        design = sm.add_constant(deltas[["Epi"]])
        model = sm.OLS(deltas[metric], design).fit(cov_type="HC3")
        rows.append(
            {
                "comparison": "+".join(case_layers) + "_vs_" + reference,
                "metric": metric,
                "n_donors": len(deltas),
                "unadjusted_mean_delta": deltas[metric].mean(),
                "epithelial_adjusted_intercept": model.params["const"],
                "ci_low": model.conf_int().loc["const", 0],
                "ci_high": model.conf_int().loc["const", 1],
                "p_value": model.pvalues["const"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    scores = pd.read_csv(
        OUT / "GSE167297_epithelial_pseudobulk_scores.tsv",
        sep="\t",
        index_col=0,
    )
    result = pd.concat(
        [
            paired_adjusted(scores, "Normal", ["Superficial", "Deep"]),
            paired_adjusted(scores, "Superficial", ["Deep"]),
        ],
        ignore_index=True,
    )
    result.to_csv(
        OUT / "GSE167297_epithelial_pair_adjusted_sensitivity.tsv",
        sep="\t",
        index=False,
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
