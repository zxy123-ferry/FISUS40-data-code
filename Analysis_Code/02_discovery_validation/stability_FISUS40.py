from __future__ import annotations
import os

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
OUT = ROOT / "analysis"
sys.path.insert(0, str(ROOT / "scripts"))
from discover_residual_K_regulators import random_effects  # noqa: E402


def select(frame: pd.DataFrame) -> list[str]:
    selected = []
    for program, part in frame.groupby("program"):
        strict = part[
            part["k_cohorts"].ge(7)
            & part["positive_cohorts"].ge(6)
            & part["estimate_rho"].gt(0)
        ].sort_values(
            ["estimate_rho", "min_cohort_rho", "FDR"],
            ascending=[False, False, True],
        )
        selected.extend(strict.head(20)["gene"].tolist())
    return selected


def main() -> None:
    cohort_stats = pd.read_csv(
        OUT / "FISUS40_gene_cohort_statistics.tsv",
        sep="\t",
    )
    frozen = pd.read_csv(OUT / "FISUS40_frozen_genes.tsv", sep="\t")
    frozen_genes = set(frozen["gene"])
    selections = []
    frequencies = Counter()
    for left_out in sorted(cohort_stats["cohort"].unique()):
        frame = cohort_stats[~cohort_stats["cohort"].eq(left_out)]
        meta_rows = []
        for gene, group in frame.groupby("gene"):
            result = random_effects(
                np.arctanh(group["rho_residual_K"].clip(-0.999, 0.999)),
                1 / (group["n"] - 3),
            )
            meta_rows.append(
                {
                    "gene": gene,
                    "program": group["program"].iloc[0],
                    "k_cohorts": len(group),
                    "positive_cohorts": int((group["rho_residual_K"] > 0).sum()),
                    "min_cohort_rho": group["rho_residual_K"].min(),
                    **result,
                }
            )
        meta = pd.DataFrame(meta_rows)
        meta["FDR"] = multipletests(meta["p_value"], method="fdr_bh")[1]
        selected = select(meta)
        selections.append(
            {
                "left_out_cohort": left_out,
                "n_selected": len(selected),
                "overlap_with_FISUS40": len(set(selected) & frozen_genes),
                "jaccard_with_FISUS40": len(set(selected) & frozen_genes)
                / len(set(selected) | frozen_genes),
                "selected_genes": ";".join(selected),
            }
        )
        frequencies.update(selected)
    result = pd.DataFrame(selections)
    result.to_csv(
        OUT / "FISUS40_leave_one_cohort_out_selection.tsv",
        sep="\t",
        index=False,
    )
    stability = pd.DataFrame(
        [
            {
                "gene": gene,
                "in_full_signature": gene in frozen_genes,
                "leave_one_out_selection_count": count,
                "leave_one_out_selection_frequency": count / len(selections),
            }
            for gene, count in frequencies.items()
        ]
    ).sort_values(
        ["leave_one_out_selection_count", "gene"],
        ascending=[False, True],
    )
    stability.to_csv(
        OUT / "FISUS40_leave_one_cohort_out_gene_frequency.tsv",
        sep="\t",
        index=False,
    )
    print(result.to_string(index=False))
    print(
        "mean overlap",
        result["overlap_with_FISUS40"].mean(),
        "median Jaccard",
        result["jaccard_with_FISUS40"].median(),
    )


if __name__ == "__main__":
    main()
