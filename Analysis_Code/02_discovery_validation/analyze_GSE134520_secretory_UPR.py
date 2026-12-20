from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
SOURCE = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1"))
REGULATOR = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))
RAW = SOURCE / "data" / "raw" / "GSE134520"
OUT = ROOT / "analysis"
sys.path.insert(0, str(SOURCE / "scripts"))
import analysis_lib as ars  # noqa: E402


def main() -> None:
    gene_sets = ars.read_gmt()
    ps_genes = [gene.upper() for gene in gene_sets["Protein Secretion"]]
    upr_genes = [gene.upper() for gene in gene_sets["Unfolded Protein Response"]]
    wanted = set(ps_genes) | set(upr_genes)
    frozen = {
        size: pd.read_csv(
            OUT / f"FISUS{size}_frozen_genes.tsv",
            sep="\t",
        )["gene"].tolist()
        for size in [30, 40, 50]
    }
    score_table = pd.read_csv(
        REGULATOR / "signature_analysis" / "GSE134520_signature_cell_scores.tsv",
        sep="\t",
    )
    sample_scores = []
    for path in sorted(RAW.glob("*.txt.gz")):
        sample = path.name.removesuffix(".gz")
        selected = []
        total = None
        reader = pd.read_csv(path, sep="\t", index_col=0, chunksize=500, low_memory=False)
        for chunk in reader:
            chunk.index = chunk.index.astype(str).str.upper()
            values = np.nan_to_num(chunk.to_numpy(dtype=np.float32), nan=0.0)
            total = values.sum(axis=0, dtype=np.float64) if total is None else total + values.sum(
                axis=0, dtype=np.float64
            )
            keep = chunk.index.isin(wanted)
            if keep.any():
                selected.append(
                    pd.DataFrame(
                        values[keep],
                        index=chunk.index[keep],
                        columns=chunk.columns,
                    )
                )
        matrix = pd.concat(selected).groupby(level=0).sum()
        matrix = matrix.div(np.maximum(total, 1.0), axis=1) * 10_000
        log_expression = np.log1p(matrix)
        z = log_expression.sub(log_expression.mean(axis=1), axis=0).div(
            log_expression.std(axis=1).replace(0, np.nan),
            axis=0,
        ).fillna(0)
        ps_present = [gene for gene in ps_genes if gene in z.index]
        upr_present = [gene for gene in upr_genes if gene in z.index]
        cell_scores = pd.DataFrame(
            {
                "barcode": z.columns,
                "PS": z.loc[ps_present].mean(axis=0).to_numpy(),
                "UPR": z.loc[upr_present].mean(axis=0).to_numpy(),
            }
        )
        cell_scores["PS_UPR"] = (cell_scores["PS"] + cell_scores["UPR"]) / 2
        for size, genes in frozen.items():
            present = [gene for gene in genes if gene in z.index]
            cell_scores[f"FISUS{size}"] = z.loc[present].mean(axis=0).to_numpy()
        existing = score_table[score_table["sample"].eq(sample)]
        cell_scores["sample"] = sample
        merged = existing[["sample", "barcode", "K"]].merge(
            cell_scores,
            on=["sample", "barcode"],
            how="inner",
        )
        sample_scores.append(
            {
                "sample": sample,
                "n_cells": len(merged),
                "K": merged["K"].mean(),
                "PS": merged["PS"].mean(),
                "UPR": merged["UPR"].mean(),
                "PS_UPR": merged["PS_UPR"].mean(),
                **{
                    f"FISUS{size}": merged[f"FISUS{size}"].mean()
                    for size in [30, 40, 50]
                },
            }
        )
        print(sample, len(merged))
    sample = pd.DataFrame(sample_scores)
    sample.to_csv(
        OUT / "GSE134520_secretory_UPR_sample_scores.tsv",
        sep="\t",
        index=False,
    )
    rows = []
    for feature in ["PS", "UPR", "PS_UPR", "FISUS30", "FISUS40", "FISUS50"]:
        rho, p_value = spearmanr(sample[feature], sample["K"])
        rows.append(
            {
                "feature": feature,
                "n_samples": len(sample),
                "rho_K": rho,
                "p_value": p_value,
            }
        )
    pd.DataFrame(rows).to_csv(
        OUT / "GSE134520_secretory_UPR_tests.tsv",
        sep="\t",
        index=False,
    )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
