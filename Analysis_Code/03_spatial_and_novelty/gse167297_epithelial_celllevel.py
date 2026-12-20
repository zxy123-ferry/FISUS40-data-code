from __future__ import annotations
import os

from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr, wilcoxon


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/revision_v17_novelty_20261125"))
OUT = ROOT / "analysis"


def main() -> None:
    scores = pd.read_csv(
        OUT / "GSE167297_infercnv_cell_scores.tsv.gz", sep="\t"
    )
    rows = []
    for sample, frame in scores.groupby("sample"):
        covariates = sm.add_constant(frame[["FOXM1_signature", "Epi"]])
        residual = sm.OLS(frame["K"], covariates).fit().resid
        rho, p = spearmanr(frame["FISUS40"], residual)
        rows.append(
            {
                "sample": sample,
                "donor": frame["donor"].iloc[0],
                "layer": frame["layer"].iloc[0],
                "n_cells": len(frame),
                "partial_rho": rho,
                "p": p,
            }
        )
    sample_results = pd.DataFrame(rows)
    sample_results.to_csv(
        OUT / "GSE167297_epithelial_celllevel_partial.tsv",
        sep="\t",
        index=False,
    )
    donors = (
        sample_results.groupby("donor")
        .agg(
            n_samples=("sample", "nunique"),
            mean_partial_rho=("partial_rho", "mean"),
        )
        .reset_index()
    )
    donors["wilcoxon_p"] = wilcoxon(
        donors["mean_partial_rho"],
        alternative="two-sided",
        method="exact",
    ).pvalue
    donors.to_csv(
        OUT / "GSE167297_epithelial_donor_celllevel_tests.tsv",
        sep="\t",
        index=False,
    )
    print(sample_results.to_string(index=False))
    print(donors.to_string(index=False))


if __name__ == "__main__":
    main()
