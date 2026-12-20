from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata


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
import independent_bulk_holdout as holdout  # noqa: E402


AXIS = {"FOXM1", "E2F1", "TFDP1", "LDHA", "PKM", "PKM2"}
IMMUNE = ["PTPRC", "CD3D", "CD3E", "CD2", "CD14", "LYZ", "CD68"]
STROMAL = ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FN1", "ACTA2", "PDGFRB"]
ENDOTHELIAL = ["PECAM1", "VWF", "KDR", "EMCN"]


def ranks(values: np.ndarray) -> np.ndarray:
    return (rankdata(values) - (len(values) + 1) / 2) / (
        np.sqrt((len(values) ** 2 - 1) / 12)
    )


def null_for_cohort(
    cohort: str,
    expression: pd.DataFrame,
    gene_sets: dict[str, list[str]],
    selected: pd.DataFrame,
    permutations: int = 2000,
    seed: int = 20261210,
) -> dict[str, float]:
    expression = expression.copy()
    expression.index = expression.index.astype(str).str.upper()
    expression = expression.groupby(level=0).mean()
    z = ars.zscore_rows(expression)
    signature_genes = pd.read_csv(
        REGULATOR / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    ).query("signature == 'FOXM1_activity_primary'")["gene"].tolist()
    scores = holdout.score_expression(expression, signature_genes, gene_sets)
    axis_present = [gene for gene in AXIS if gene in z.index]
    scores["axis"] = z.loc[axis_present].mean(axis=0)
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
            "axis",
            "immune",
            "stromal",
            "endothelial",
        ]
    ].to_numpy(float)
    design = sm.add_constant(covariates, has_constant="add")
    residual = sm.OLS(scores["K_leave_signature_out"], design).fit().resid
    y_rank = ranks(residual.to_numpy(float))

    excluded = (
        set(signature_genes)
        | AXIS
        | set(gene_sets["Glycolysis"])
        | set(gene_sets["CELL_CYCLE"])
        | set(gene_sets["E2F Targets"])
        | set(gene_sets["Myc Targets V1"])
        | set(gene_sets["Myc Targets V2"])
    )
    pool = {
        "Protein Secretion": [
            gene
            for gene in gene_sets["Protein Secretion"]
            if gene not in excluded
            and gene in z.index
            and gene not in set(selected["gene"])
        ],
        "UPR": [
            gene
            for gene in gene_sets["Unfolded Protein Response"]
            if gene not in excluded
            and gene in z.index
            and gene not in set(selected["gene"])
        ],
    }
    true_genes = [gene for gene in selected["gene"] if gene in z.index]
    true_score = z.loc[true_genes].mean(axis=0)
    true_rho = float(np.mean(ranks(true_score.to_numpy(float)) * y_rank))
    rng = np.random.default_rng(seed)
    null_rows = []
    for _ in range(permutations):
        genes = (
            rng.choice(pool["Protein Secretion"], 20, replace=False).tolist()
            + rng.choice(pool["UPR"], 20, replace=False).tolist()
        )
        score = z.loc[genes].mean(axis=0).to_numpy(float)
        null_rows.append(float(np.mean(ranks(score) * y_rank)))
    null = np.asarray(null_rows)
    return {
        "cohort": cohort,
        "n": len(scores),
        "true_rho": true_rho,
        "null_mean": null.mean(),
        "null_sd": null.std(ddof=1),
        "z_score": (true_rho - null.mean()) / null.std(ddof=1),
        "empirical_p_greater": (np.sum(null >= true_rho) + 1)
        / (permutations + 1),
        "permutations": permutations,
    }


def main() -> None:
    selected = pd.read_csv(OUT / "FISUS40_frozen_genes.tsv", sep="\t")
    gene_sets = ars.read_gmt()
    expression_84437, _ = holdout.load_gse84437()
    expression_208099, _ = holdout.load_gse208099()
    rows = [
        null_for_cohort(
            "GSE84437",
            expression_84437,
            gene_sets,
            selected,
        ),
        null_for_cohort(
            "GSE208099",
            expression_208099,
            gene_sets,
            selected,
        ),
    ]
    result = pd.DataFrame(rows)
    result.to_csv(
        OUT / "FISUS40_holdout_random_signature_null.tsv",
        sep="\t",
        index=False,
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
