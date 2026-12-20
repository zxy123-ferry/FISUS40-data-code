from __future__ import annotations
import os

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr, wilcoxon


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


AXIS = ["FOXM1", "E2F1", "TFDP1", "LDHA", "PKM"]
IMMUNE = ["PTPRC", "CD3D", "CD3E", "CD2", "CD14", "LYZ", "CD68"]
STROMAL = ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FN1", "ACTA2", "PDGFRB"]
ENDOTHELIAL = ["PECAM1", "VWF", "KDR", "EMCN"]
SIZES = [30, 40, 50]


def load_frozen(size: int) -> pd.DataFrame:
    path = OUT / f"FISUS{size}_frozen_genes.tsv"
    hash_path = OUT / f"FISUS{size}_frozen_genes.sha256"
    expected = hash_path.read_text(encoding="utf-8").split()[0]
    observed = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected != observed:
        raise ValueError(f"FISUS{size} signature hash mismatch")
    return pd.read_csv(path, sep="\t")


def module_scores(expression: pd.DataFrame) -> dict[int, pd.Series]:
    expression = expression.copy()
    expression.index = expression.index.astype(str).str.upper()
    expression = expression.groupby(level=0).mean()
    z = ars.zscore_rows(expression)
    output = {}
    for size in SIZES:
        genes = load_frozen(size)["gene"].tolist()
        present = [gene for gene in genes if gene in z.index]
        output[size] = z.loc[present].mean(axis=0)
    return output


def marker_scores(z: pd.DataFrame) -> pd.DataFrame:
    output = pd.DataFrame(index=z.columns)
    for name, genes in {
        "axis": AXIS,
        "immune": IMMUNE,
        "stromal": STROMAL,
        "endothelial": ENDOTHELIAL,
    }.items():
        present = [gene for gene in genes if gene in z.index]
        output[name] = z.loc[present].mean(axis=0)
    return output


def evaluate_expression_holdout(
    cohort: str,
    expression: pd.DataFrame,
    gene_sets: dict[str, list[str]],
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    expression = expression.copy()
    expression.index = expression.index.astype(str).str.upper()
    expression = expression.groupby(level=0).mean()
    signature_genes = pd.read_csv(
        REGULATOR / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    ).query("signature == 'FOXM1_activity_primary'")["gene"].tolist()
    scores = holdout.score_expression(expression, signature_genes, gene_sets)
    z = ars.zscore_rows(expression)
    markers = marker_scores(z)
    modules = module_scores(expression)
    frames = {}
    for size in SIZES:
        frames[size] = scores.join(modules[size].rename(f"FISUS{size}")).join(markers)
    rows = []
    for size in SIZES:
        frame = frames[size]
        covariates = frame[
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
        residual = sm.OLS(frame["K_leave_signature_out"], design).fit().resid
        rho, p_value = spearmanr(frame[f"FISUS{size}"], residual)
        raw_rho, raw_p = spearmanr(frame[f"FISUS{size}"], frame["K_leave_signature_out"])
        rows.append(
            {
                "cohort": cohort,
                "signature_size": size,
                "n": len(frame),
                "rho_raw_K": raw_rho,
                "raw_p": raw_p,
                "rho_full_composition_residual_K": rho,
                "residual_p": p_value,
            }
        )
        frame[f"K_FISUS{size}_residual"] = residual
    return pd.DataFrame(rows), frames


def main() -> None:
    for size in SIZES:
        load_frozen(size)
    gene_sets = ars.read_gmt()
    rows = []
    sample_outputs = {}

    expression_84437, _ = holdout.load_gse84437()
    result, frames = evaluate_expression_holdout(
        "GSE84437",
        expression_84437,
        gene_sets,
    )
    rows.append(result)
    sample_outputs["GSE84437_FISUS40_samples.tsv"] = frames[40]

    expression_208099, metadata_208099 = holdout.load_gse208099()
    result, frames = evaluate_expression_holdout(
        "GSE208099",
        expression_208099,
        gene_sets,
    )
    rows.append(result)
    sample_outputs["GSE208099_FISUS40_samples.tsv"] = frames[40]

    tcga_expression = pd.read_csv(
        OUT / "TCGA_STAD_FISUS_required_expression.tsv.gz",
        sep="\t",
        index_col=0,
    )
    tcga_scores = pd.read_csv(
        OUT / "TCGA_STAD_full_signature_scores.tsv",
        sep="\t",
        index_col=0,
    )
    tcga_z = ars.zscore_rows(tcga_expression)
    tcga_markers = marker_scores(tcga_z)
    tcga_modules = module_scores(tcga_expression)
    tcga_frames = {}
    for size in SIZES:
        tcga_frames[size] = tcga_scores.join(
            tcga_modules[size].rename(f"FISUS{size}")
        ).join(tcga_markers)
        frame = tcga_frames[size]
        covariates = frame[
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
        residual = sm.OLS(frame["K_leave_signature_out"], design).fit().resid
        rho, p_value = spearmanr(frame[f"FISUS{size}"], residual)
        raw_rho, raw_p = spearmanr(frame[f"FISUS{size}"], frame["K_leave_signature_out"])
        rows.append(
            pd.DataFrame(
                [
                    {
                        "cohort": "TCGA-STAD",
                        "signature_size": size,
                        "n": len(frame),
                        "rho_raw_K": raw_rho,
                        "raw_p": raw_p,
                        "rho_full_composition_residual_K": rho,
                        "residual_p": p_value,
                    }
                ]
            )
        )
        frame[f"K_FISUS{size}_residual"] = residual
    sample_outputs["TCGA_STAD_FISUS40_samples.tsv"] = tcga_frames[40]

    results = pd.concat(rows, ignore_index=True)
    results.to_csv(
        OUT / "FISUS_frozen_bulk_validation.tsv",
        sep="\t",
        index=False,
    )
    for filename, frame in sample_outputs.items():
        frame.to_csv(OUT / filename, sep="\t")

    # GSE208099 paired validation of the frozen 40-gene score.
    gse208 = sample_outputs["GSE208099_FISUS40_samples.tsv"].copy()
    metadata_indexed = metadata_208099.set_index("Sample_geo_accession").reindex(
        gse208.index
    )
    titles = metadata_indexed["Sample_title"].astype(str).reset_index(drop=True)
    gse208 = gse208.reset_index(drop=True)
    parts = titles.str.extract(
        r"^\s*(\S+)\s+(tumor|adjacent\s+normal)\s+(\d+)\s*$",
        expand=True,
        flags=2,
    )
    gse208["tissue"] = np.where(
        titles.str.lower().str.contains("tumor"),
        "tumor",
        "normal",
    )
    gse208["pair"] = parts[0].fillna("") + "_" + parts[2].fillna("")
    paired_rows = []
    for pair, frame in gse208.groupby("pair"):
        if set(frame["tissue"]) != {"tumor", "normal"}:
            continue
        tumor = frame[frame["tissue"].eq("tumor")].iloc[0]
        normal = frame[frame["tissue"].eq("normal")].iloc[0]
        paired_rows.append(
            {
                "pair": pair,
                "delta_FISUS40": tumor["FISUS40"] - normal["FISUS40"],
                "delta_K": tumor["K_leave_signature_out"]
                - normal["K_leave_signature_out"],
                "delta_Epi": tumor["Epi"] - normal["Epi"],
            }
        )
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(
        OUT / "GSE208099_FISUS40_paired_deltas.tsv",
        sep="\t",
        index=False,
    )
    rho, p_value = spearmanr(paired["delta_FISUS40"], paired["delta_K"])
    test = wilcoxon(paired["delta_FISUS40"], alternative="two-sided", method="exact")
    design = sm.add_constant(paired[["delta_Epi"]])
    model = sm.OLS(paired["delta_FISUS40"], design).fit(cov_type="HC3")
    paired_summary = pd.DataFrame(
        [
            {
                "rho_delta_FISUS40_deltaK": rho,
                "correlation_p": p_value,
                "mean_delta_FISUS40": paired["delta_FISUS40"].mean(),
                "delta_wilcoxon_p": test.pvalue,
                "epi_adjusted_intercept": model.params["const"],
                "ci_low": model.conf_int().loc["const", 0],
                "ci_high": model.conf_int().loc["const", 1],
                "adjusted_p": model.pvalues["const"],
            }
        ]
    )
    paired_summary.to_csv(
        OUT / "GSE208099_FISUS40_paired_summary.tsv",
        sep="\t",
        index=False,
    )
    print(results.to_string(index=False))
    print(paired_summary.to_string(index=False))


if __name__ == "__main__":
    main()
