from __future__ import annotations
import os

import hashlib
import sys
from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
SOURCE = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1"))
OUT = ROOT / "analysis"
sys.path.insert(0, str(SOURCE / "scripts"))
import analysis_lib as ars  # noqa: E402


AXIS = ["FOXM1", "E2F1", "TFDP1", "LDHA", "PKM"]
IMMUNE = ["PTPRC", "CD3D", "CD3E", "CD2", "CD14", "LYZ", "CD68"]
STROMAL = ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FN1", "ACTA2", "PDGFRB"]
ENDOTHELIAL = ["PECAM1", "VWF", "KDR", "EMCN"]


def load_frozen(size: int) -> list[str]:
    path = OUT / f"FISUS{size}_frozen_genes.tsv"
    hash_path = OUT / f"FISUS{size}_frozen_genes.sha256"
    expected = hash_path.read_text(encoding="utf-8").split()[0]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"FISUS{size} signature hash mismatch")
    return pd.read_csv(path, sep="\t")["gene"].tolist()


def main() -> None:
    expression = pd.read_csv(
        OUT / "GSE167297_epithelial_pseudobulk_log1p_cpm.tsv.gz",
        sep="\t",
        index_col=0,
    )
    expression.index = expression.index.astype(str).str.upper()
    z = ars.zscore_rows(expression)
    scores = pd.read_csv(
        OUT / "GSE167297_epithelial_pseudobulk_scores.tsv",
        sep="\t",
        index_col=0,
    )
    for size in [30, 40, 50]:
        genes = load_frozen(size)
        present = [gene for gene in genes if gene in z.index]
        scores[f"FISUS{size}"] = z.loc[present].mean(axis=0)
    for name, genes in {
        "axis": AXIS,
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
            "G2M",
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
    rows = []
    for size in [30, 40, 50]:
        rho, p_value = spearmanr(scores[f"FISUS{size}"], residual)
        raw_rho, raw_p = spearmanr(scores[f"FISUS{size}"], scores["K_leave_signature_out"])
        rows.append(
            {
                "cohort": "GSE167297 epithelial pseudobulk",
                "signature_size": size,
                "n_samples": len(scores),
                "rho_raw_K": raw_rho,
                "raw_p": raw_p,
                "rho_full_composition_residual_K": rho,
                "residual_p": p_value,
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(
        OUT / "GSE167297_FISUS_frozen_validation.tsv",
        sep="\t",
        index=False,
    )
    scores.to_csv(
        OUT / "GSE167297_FISUS_frozen_sample_scores.tsv",
        sep="\t",
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
