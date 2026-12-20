from __future__ import annotations
import os

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
SOURCE = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1"))
REGULATOR = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))
RAW = SOURCE / "data" / "raw" / "GSE134520"
OUT = ROOT / "analysis"
GENES = [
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
]


def read_candidate_file(path: Path) -> pd.DataFrame:
    selected = []
    library = None
    reader = pd.read_csv(path, sep="\t", index_col=0, chunksize=500, low_memory=False)
    for chunk in reader:
        chunk.index = chunk.index.astype(str).str.upper()
        values = np.nan_to_num(chunk.to_numpy(dtype=np.float32), nan=0.0)
        if library is None:
            library = values.sum(axis=0, dtype=np.float64)
        else:
            library += values.sum(axis=0, dtype=np.float64)
        keep = chunk.index.isin(GENES)
        if keep.any():
            selected.append(
                pd.DataFrame(values[keep], index=chunk.index[keep], columns=chunk.columns)
            )
    matrix = pd.concat(selected).groupby(level=0).sum()
    cpm = matrix.div(np.maximum(library, 1.0), axis=1) * 10_000
    return np.log1p(cpm)


def main() -> None:
    cells = []
    for path in sorted(RAW.glob("*.txt.gz")):
        sample = path.name.removesuffix(".gz")
        expression = read_candidate_file(path).T
        expression = expression.apply(lambda column: (column - column.mean()) / column.std(ddof=0))
        expression["sample"] = sample
        expression = expression.reset_index().rename(columns={"index": "barcode"})
        cells.append(expression)
        print(sample, len(expression))
    candidate_cells = pd.concat(cells, ignore_index=True)
    scores = pd.read_csv(
        REGULATOR / "signature_analysis" / "GSE134520_signature_cell_scores.tsv",
        sep="\t",
    )
    merged = scores.merge(
        candidate_cells,
        on=["sample", "barcode"],
        how="inner",
        validate="one_to_one",
    )
    merged.to_csv(
        OUT / "GSE134520_candidate_TF_cell_scores.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    merged["CREB3_PREB_module"] = merged[["CREB3", "PREB"]].mean(axis=1)
    sample = (
        merged.groupby(["sample", "stage"])
        .agg(
            n_cells=("barcode", "size"),
            K=("K", "mean"),
            CREB3=("CREB3", "mean"),
            PREB=("PREB", "mean"),
            HES1=("HES1", "mean"),
            FOSL2=("FOSL2", "mean"),
            SOX11=("SOX11", "mean"),
            ELF4=("ELF4", "mean"),
            JRKL=("JRKL", "mean"),
            CREB3L4=("CREB3L4", "mean"),
            MXD1=("MXD1", "mean"),
            ZNF41=("ZNF41", "mean"),
            THAP5=("THAP5", "mean"),
            MYCN=("MYCN", "mean"),
            TFCP2L1=("TFCP2L1", "mean"),
            ZNF639=("ZNF639", "mean"),
            CREB3_PREB_module=("CREB3_PREB_module", "mean"),
        )
        .reset_index()
    )
    sample.to_csv(
        OUT / "GSE134520_candidate_TF_sample_summary.tsv",
        sep="\t",
        index=False,
    )
    rows = []
    for feature in [*GENES, "CREB3_PREB_module"]:
        rho, p_value = spearmanr(sample[feature], sample["K"])
        rows.append(
            {
                "feature": feature,
                "n_samples": len(sample),
                "rho_sample_K": rho,
                "p_value": p_value,
            }
        )
    pd.DataFrame(rows).to_csv(
        OUT / "GSE134520_candidate_TF_sample_correlations.tsv",
        sep="\t",
        index=False,
    )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
