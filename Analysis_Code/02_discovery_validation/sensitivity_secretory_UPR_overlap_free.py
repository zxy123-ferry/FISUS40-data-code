from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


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


def analyze(
    expression: pd.DataFrame,
    gene_sets: dict[str, list[str]],
    signature_genes: list[str],
) -> dict[str, float]:
    expression = expression.copy()
    expression.index = expression.index.astype(str).str.upper()
    expression = expression.groupby(level=0).mean()
    z = ars.zscore_rows(expression)
    scores = holdout.score_expression(expression, signature_genes, gene_sets)
    overlaps = (
        set(signature_genes)
        | AXIS
        | set(gene_sets["Glycolysis"])
        | set(gene_sets["CELL_CYCLE"])
        | set(gene_sets["E2F Targets"])
        | set(gene_sets["Myc Targets V1"])
        | set(gene_sets["Myc Targets V2"])
    )
    ps = [
        gene
        for gene in gene_sets["Protein Secretion"]
        if gene in z.index and gene not in overlaps
    ]
    upr = [
        gene
        for gene in gene_sets["Unfolded Protein Response"]
        if gene in z.index and gene not in overlaps
    ]
    scores["PS_overlap_free"] = z.loc[ps].mean(axis=0)
    scores["UPR_overlap_free"] = z.loc[upr].mean(axis=0)
    scores["PS_UPR_overlap_free"] = (
        scores["PS_overlap_free"] + scores["UPR_overlap_free"]
    ) / 2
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
    residual = residualize(scores["K_leave_signature_out"].to_numpy(float), covariates)
    output = {
        "n": len(scores),
        "PS_genes": len(ps),
        "UPR_genes": len(upr),
    }
    for feature in [
        "PS_overlap_free",
        "UPR_overlap_free",
        "PS_UPR_overlap_free",
    ]:
        rho, p_value = spearmanr(scores[feature], residual)
        output[f"{feature}_rho"] = rho
        output[f"{feature}_p"] = p_value
    return output


def main() -> None:
    gene_sets = ars.read_gmt()
    signature_table = pd.read_csv(
        REGULATOR / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    )
    signature_genes = signature_table[
        signature_table["signature"].eq("FOXM1_activity_primary")
    ]["gene"].tolist()
    rows = []
    for cohort in signature.BULK_COHORTS:
        expression = signature.load_expression(
            signature.PROCESSED / f"{cohort}_gene_expression.csv.gz"
        )
        rows.append(
            {
                "cohort": cohort,
                **analyze(expression, gene_sets, signature_genes),
            }
        )
    expression, _ = holdout.load_gse84437()
    rows.append(
        {
            "cohort": "GSE84437 holdout",
            **analyze(expression, gene_sets, signature_genes),
        }
    )
    expression, _ = holdout.load_gse208099()
    rows.append(
        {
            "cohort": "GSE208099 holdout",
            **analyze(expression, gene_sets, signature_genes),
        }
    )
    result = pd.DataFrame(rows)
    result.to_csv(
        OUT / "secretory_UPR_overlap_free_results.tsv",
        sep="\t",
        index=False,
    )
    discovery = result[result["cohort"].isin(signature.BULK_COHORTS)]
    meta_rows = []
    for feature in [
        "PS_overlap_free",
        "UPR_overlap_free",
        "PS_UPR_overlap_free",
    ]:
        meta_rows.append(
            {
                "feature": feature,
                "k_cohorts": len(discovery),
                "positive_cohorts": int(
                    (discovery[f"{feature}_rho"] > 0).sum()
                ),
                **random_effects(
                    np.arctanh(discovery[f"{feature}_rho"].clip(-0.999, 0.999)),
                    1 / (discovery["n"] - 3),
                ),
            }
        )
    meta = pd.DataFrame(meta_rows)
    meta.to_csv(
        OUT / "secretory_UPR_overlap_free_meta.tsv",
        sep="\t",
        index=False,
    )
    print(result.to_string(index=False))
    print(meta.to_string(index=False))


if __name__ == "__main__":
    main()
