from __future__ import annotations
import os

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
REGULATOR = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))
SOURCE = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1"))
DATA = ROOT / "raw" / "GSE167297" / "extracted"
OUT = ROOT / "analysis"
sys.path[:0] = [
    str(ROOT / "scripts"),
    str(REGULATOR),
    str(SOURCE / "scripts"),
]
import analysis_lib as ars  # noqa: E402
import independent_bulk_holdout as holdout  # noqa: E402


MARKERS = {
    "epithelial": ["EPCAM", "KRT7", "KRT8", "KRT18", "KRT19"],
    "immune": ["PTPRC", "CD3D", "CD3E", "CD2", "LYZ", "CD68"],
    "stromal": ["COL1A1", "COL3A1", "DCN", "ACTA2"],
    "endothelial": ["PECAM1", "VWF"],
}
SECRETORY_UPR_GENES = pd.read_csv(
    ROOT / "analysis" / "secretory_UPR_program_genes.tsv",
    sep="\t",
)["gene"].tolist()


def needed_genes(signature_genes: list[str], gene_sets: dict[str, list[str]]) -> set[str]:
    return set(
        set(signature_genes)
        | set(gene_sets["Glycolysis"])
        | set(gene_sets["CELL_CYCLE"])
        | set(gene_sets["E2F Targets"])
        | set(gene_sets["G2-M Checkpoint"])
        | set(gene_sets["Myc Targets V1"])
        | {
            "FOXM1",
            "E2F1",
            "TFDP1",
            "LDHA",
            "PKM",
            "PKM2",
            "CREB3",
            "PREB",
            "HES1",
            "FOSL2",
            "SOX11",
            "ELF4",
            "JRKL",
            "CREB3L4",
            "MXD1",
            "ZNF41",
            "THAP5",
            "MYCN",
            "TFCP2L1",
            "ZNF639",
        }
        | set(SECRETORY_UPR_GENES)
    ) | {gene for genes in MARKERS.values() for gene in genes}


def read_selected_counts(
    path: Path,
    wanted: set[str],
    chunksize: int = 500,
) -> tuple[pd.DataFrame, np.ndarray, int]:
    selected = []
    library = None
    n_cells = 0
    reader = pd.read_csv(
        path,
        sep="\t",
        index_col=0,
        chunksize=chunksize,
        low_memory=False,
    )
    for chunk in reader:
        chunk.index = chunk.index.astype(str).str.upper()
        values = chunk.to_numpy(dtype=np.float32, copy=False)
        values = np.nan_to_num(values, nan=0.0)
        if library is None:
            library = values.sum(axis=0, dtype=np.float64)
            n_cells = values.shape[1]
        else:
            library += values.sum(axis=0, dtype=np.float64)
        keep = chunk.index.isin(wanted)
        if keep.any():
            selected.append(
                pd.DataFrame(
                    values[keep],
                    index=chunk.index[keep],
                    columns=chunk.columns,
                )
            )
    if library is None or not selected:
        raise ValueError(f"No usable matrix in {path}")
    matrix = pd.concat(selected, axis=0)
    matrix = matrix.groupby(level=0).sum()
    return matrix, library, n_cells


def classify_epithelial(
    log_expression: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame]:
    marker_scores = pd.DataFrame(index=log_expression.columns)
    for cell_type, genes in MARKERS.items():
        present = [gene for gene in genes if gene in log_expression.index]
        marker_scores[cell_type] = log_expression.loc[present].mean(axis=0)
    others = marker_scores[["immune", "stromal", "endothelial"]].max(axis=1)
    epithelial = (
        marker_scores["epithelial"].ge(0.35)
        & marker_scores["epithelial"].gt(others + 0.15)
    )
    if int(epithelial.sum()) < 50:
        threshold = marker_scores["epithelial"].quantile(0.80)
        epithelial = marker_scores["epithelial"].ge(threshold)
    return epithelial.to_numpy(), marker_scores


def pseudobulk_epithelium(
    raw: pd.DataFrame,
    library: np.ndarray,
    epithelial: np.ndarray,
) -> pd.Series:
    selected = raw.loc[:, epithelial].sum(axis=1)
    selected_library = float(library[epithelial].sum())
    cpm = selected / max(selected_library, 1.0) * 1_000_000
    return np.log1p(cpm)


def paired_results(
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
    for metric in ["FOXM1_signature", "G", "C", "K_leave_signature_out", "Epi"]:
        values = deltas[metric].dropna().to_numpy(float)
        if len(values) < 3:
            continue
        test = wilcoxon(values, alternative="two-sided", method="exact")
        rows.append(
            {
                "comparison": "+".join(case_layers) + "_vs_" + reference,
                "metric": metric,
                "n_donors": len(values),
                "paired_mean_delta": float(np.mean(values)),
                "paired_median_delta": float(np.median(values)),
                "positive_donors": int((values > 0).sum()),
                "negative_donors": int((values < 0).sum()),
                "wilcoxon_exact_p": float(test.pvalue),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gene_sets = ars.read_gmt()
    signature = pd.read_csv(
        REGULATOR / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    )
    signature_genes = signature[
        signature["signature"].eq("FOXM1_activity_primary")
    ]["gene"].tolist()
    wanted = needed_genes(signature_genes, gene_sets)
    pseudobulk = {}
    qc_rows = []
    for index, path in enumerate(sorted(DATA.glob("*_CountMatrix.txt.gz")), start=1):
        sample = path.name.removesuffix("_CountMatrix.txt.gz")
        raw, library, n_cells = read_selected_counts(path, wanted)
        cpm = raw.div(np.maximum(library, 1.0), axis=1) * 10_000
        log_expression = np.log1p(cpm)
        epithelial, marker_scores = classify_epithelial(log_expression)
        pseudobulk[sample] = pseudobulk_epithelium(raw, library, epithelial)
        qc_rows.append(
            {
                "sample": sample,
                "n_cells": n_cells,
                "n_epithelial_cells": int(epithelial.sum()),
                "epithelial_fraction": float(epithelial.mean()),
                "selected_genes": len(raw),
                "median_library_size": float(np.median(library)),
                "median_epithelial_marker_score": float(
                    marker_scores.loc[epithelial, "epithelial"].median()
                ),
            }
        )
        print(index, sample, n_cells, int(epithelial.sum()))
    expression = pd.DataFrame(pseudobulk)
    expression.index = expression.index.astype(str).str.upper()
    expression = expression.groupby(level=0).mean()
    expression.to_csv(
        OUT / "GSE167297_epithelial_pseudobulk_log1p_cpm.tsv.gz",
        sep="\t",
        compression="gzip",
    )
    scores = holdout.score_expression(expression, signature_genes, gene_sets)
    scores.to_csv(OUT / "GSE167297_epithelial_pseudobulk_scores.tsv", sep="\t")
    qc = pd.DataFrame(qc_rows)
    qc.to_csv(OUT / "GSE167297_epithelial_cell_qc.tsv", sep="\t", index=False)

    tumor_normal = paired_results(scores, "Normal", ["Superficial", "Deep"])
    deep_superficial = paired_results(
        scores,
        "Superficial",
        ["Deep"],
    )
    donor_tests = pd.concat(
        [tumor_normal, deep_superficial],
        ignore_index=True,
    )
    donor_tests.to_csv(
        OUT / "GSE167297_epithelial_donor_level_tests.tsv",
        sep="\t",
        index=False,
    )
    print(qc.to_string(index=False))
    print(donor_tests.to_string(index=False))


if __name__ == "__main__":
    main()
