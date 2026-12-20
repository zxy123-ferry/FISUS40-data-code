from __future__ import annotations
import os

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
OUT = ROOT / "analysis"


def main() -> None:
    meta = pd.read_csv(OUT / "FISUS40_gene_meta.tsv", sep="\t")
    eligible = meta[
        meta["k_cohorts"].ge(8)
        & meta["positive_cohorts"].ge(7)
        & meta["estimate_rho"].gt(0)
    ].copy()
    for size, per_program in [(30, 15), (50, 25)]:
        selected = []
        for program, frame in eligible.groupby("program"):
            frame = frame.sort_values(
                ["estimate_rho", "min_cohort_rho", "FDR"],
                ascending=[False, False, True],
            )
            if len(frame) < per_program:
                raise ValueError(
                    f"{program} has only {len(frame)} eligible genes for {size}"
                )
            chosen = frame.head(per_program).copy()
            chosen["selection_program_rank"] = np.arange(1, len(chosen) + 1)
            selected.append(chosen)
        selected = pd.concat(selected, ignore_index=True)
        selected["overall_rank"] = np.arange(1, len(selected) + 1)
        selected = selected[
            [
                "overall_rank",
                "program",
                "selection_program_rank",
                "gene",
                "k_cohorts",
                "positive_cohorts",
                "median_cohort_rho",
                "min_cohort_rho",
                "estimate_rho",
                "ci_low",
                "ci_high",
                "p_value",
                "FDR",
            ]
        ]
        path = OUT / f"FISUS{size}_frozen_genes.tsv"
        selected.to_csv(path, sep="\t", index=False)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        (OUT / f"FISUS{size}_frozen_genes.sha256").write_text(
            f"{digest}  {path.name}\n",
            encoding="utf-8",
        )
        print(size, digest)


if __name__ == "__main__":
    main()
