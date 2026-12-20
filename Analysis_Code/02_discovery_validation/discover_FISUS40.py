from __future__ import annotations
import os

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
REGULATOR = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))
SOURCE = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1"))
OUT = ROOT / "analysis"
sys.path[:0] = [
    str(ROOT / "scripts"),
    str(REGULATOR),
    str(SOURCE / "scripts"),
]
import analysis_lib as ars  # noqa: E402
import analyze_foxm1_signature as signature  # noqa: E402
import independent_bulk_holdout as holdout  # noqa: E402
from discover_residual_K_regulators import random_effects, residualize  # noqa: E402


AXIS = {"FOXM1", "E2F1", "TFDP1", "LDHA", "PKM", "PKM2"}
IMMUNE = ["PTPRC", "CD3D", "CD3E", "CD2", "CD14", "LYZ", "CD68"]
STROMAL = ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FN1", "ACTA2", "PDGFRB"]
ENDOTHELIAL = ["PECAM1", "VWF", "KDR", "EMCN"]
N_PER_PROGRAM = 20


def main() -> None:
    gene_sets = ars.read_gmt()
    signature_table = pd.read_csv(
        REGULATOR / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    )
    foXM1_signature = signature_table[
        signature_table["signature"].eq("FOXM1_activity_primary")
    ]["gene"].tolist()
    excluded = (
        set(foXM1_signature)
        | AXIS
        | set(gene_sets["Glycolysis"])
        | set(gene_sets["CELL_CYCLE"])
        | set(gene_sets["E2F Targets"])
        | set(gene_sets["Myc Targets V1"])
        | set(gene_sets["Myc Targets V2"])
    )
    programs = {
        "Protein Secretion": [
            gene
            for gene in gene_sets["Protein Secretion"]
            if gene not in excluded
        ],
        "UPR": [
            gene
            for gene in gene_sets["Unfolded Protein Response"]
            if gene not in excluded
        ],
    }
    candidate_to_program = {
        gene: program
        for program, genes in programs.items()
        for gene in genes
    }
    candidates = sorted(candidate_to_program)
    cohort_rows = []
    for cohort in signature.BULK_COHORTS:
        expression = signature.load_expression(
            signature.PROCESSED / f"{cohort}_gene_expression.csv.gz"
        )
        expression.index = expression.index.astype(str).str.upper()
        expression = expression.groupby(level=0).mean()
        z = ars.zscore_rows(expression)
        scores = holdout.score_expression(expression, foXM1_signature, gene_sets)
        axis_present = [gene for gene in AXIS if gene in z.index]
        scores["axis_score"] = z.loc[axis_present].mean(axis=0)
        for name, genes in {
            "immune": IMMUNE,
            "stromal": STROMAL,
            "endothelial": ENDOTHELIAL,
        }.items():
            present = [gene for gene in genes if gene in z.index]
            scores[name] = z.loc[present].mean(axis=0)
        covariates = scores[
            [
                "FOXM1_signature",
                "E2F",
                "MYC",
                "Epi",
                "axis_score",
                "immune",
                "stromal",
                "endothelial",
            ]
        ].to_numpy(float)
        residual_k = residualize(
            scores["K_leave_signature_out"].to_numpy(float),
            covariates,
        )
        present = [gene for gene in candidates if gene in z.index]
        for gene in present:
            values = z.loc[gene].to_numpy(float)
            if np.unique(values).size < 3:
                continue
            rho, p_value = spearmanr(values, residual_k)
            cohort_rows.append(
                {
                    "cohort": cohort,
                    "gene": gene,
                    "program": candidate_to_program[gene],
                    "n": len(values),
                    "rho_residual_K": rho,
                    "p_value": p_value,
                }
            )
        print(cohort, len(present), len(expression.columns))
    cohort_results = pd.DataFrame(cohort_rows)
    cohort_results.to_csv(
        OUT / "FISUS40_gene_cohort_statistics.tsv",
        sep="\t",
        index=False,
    )
    meta_rows = []
    for gene, frame in cohort_results.groupby("gene"):
        if len(frame) < 7:
            continue
        result = random_effects(
            np.arctanh(frame["rho_residual_K"].clip(-0.999, 0.999)),
            1 / (frame["n"] - 3),
        )
        meta_rows.append(
            {
                "gene": gene,
                "program": frame["program"].iloc[0],
                "k_cohorts": len(frame),
                "positive_cohorts": int((frame["rho_residual_K"] > 0).sum()),
                "negative_cohorts": int((frame["rho_residual_K"] < 0).sum()),
                "median_cohort_rho": float(frame["rho_residual_K"].median()),
                "min_cohort_rho": float(frame["rho_residual_K"].min()),
                "max_cohort_rho": float(frame["rho_residual_K"].max()),
                **result,
            }
        )
    meta = pd.DataFrame(meta_rows)
    meta["FDR"] = multipletests(meta["p_value"], method="fdr_bh")[1]
    meta = meta.sort_values(
        ["program", "positive_cohorts", "estimate_rho", "FDR"],
        ascending=[True, False, False, True],
    )
    meta.to_csv(
        OUT / "FISUS40_gene_meta.tsv",
        sep="\t",
        index=False,
    )

    selected = []
    for program, frame in meta.groupby("program"):
        strict = frame[
            frame["k_cohorts"].ge(8)
            & frame["positive_cohorts"].ge(7)
            & frame["estimate_rho"].gt(0)
        ].sort_values(
            ["estimate_rho", "min_cohort_rho", "FDR"],
            ascending=[False, False, True],
        )
        if len(strict) < N_PER_PROGRAM:
            raise ValueError(
                f"{program}: only {len(strict)} genes pass the frozen selection criteria"
            )
        chosen = strict.head(N_PER_PROGRAM).copy()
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
    signature_path = OUT / "FISUS40_frozen_genes.tsv"
    selected.to_csv(signature_path, sep="\t", index=False)
    digest = hashlib.sha256(signature_path.read_bytes()).hexdigest()
    (OUT / "FISUS40_frozen_genes.sha256").write_text(
        f"{digest}  FISUS40_frozen_genes.tsv\n",
        encoding="utf-8",
    )
    print(selected.to_string(index=False))
    print("SHA256", digest)


if __name__ == "__main__":
    main()
