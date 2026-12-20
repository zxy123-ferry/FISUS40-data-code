from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, wilcoxon
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.multitest import multipletests
from statsmodels.tools import add_constant


ROOT = Path(fr"{os.environ['USERPROFILE']}\Desktop\outputs\advanced_drylab_20261125")
SPATIAL = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\dataset_expansion_20261121"
    r"\spatial_round10"
)
EXTRACTED = SPATIAL / "extracted" / "GSE270678"
SPOT_SCORES = SPATIAL / "analysis" / "GSE270678_spot_scores.tsv"
PATHWAY_GENES = ROOT / "analysis" / "GSE270678_secretory_UPR_genes.tsv.gz"
SPOT_GENES = ROOT / "analysis" / "GSE270678_spot_selected_genes.tsv.gz"
REGULATOR = Path(fr"{os.environ['USERPROFILE']}\Desktop\outputs\regulator_analysis_20261123")
OUT = ROOT / "analysis"
IMMUNE = ["PTPRC", "CD3D", "CD3E", "CD2", "CD14", "LYZ", "CD68"]
STROMAL = ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FN1", "ACTA2", "PDGFRB"]
ENDOTHELIAL = ["PECAM1", "VWF", "KDR", "EMCN"]
SIZES = [30, 40, 50]


def load_frozen(size: int) -> list[str]:
    path = OUT / f"FISUS{size}_frozen_genes.tsv"
    hash_path = OUT / f"FISUS{size}_frozen_genes.sha256"
    expected = hash_path.read_text(encoding="utf-8").split()[0]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"FISUS{size} signature hash mismatch")
    return pd.read_csv(path, sep="\t")["gene"].tolist()


def neighbor_enrichment(
    focal: np.ndarray,
    target: np.ndarray,
    neighbors: np.ndarray,
    permutations: int = 2000,
) -> tuple[float, float]:
    focal_high = focal >= np.quantile(focal, 0.8)
    target_high = target >= np.quantile(target, 0.8)
    neighbor_target = target_high[neighbors].mean(axis=1)
    observed = neighbor_target[focal_high].mean() - neighbor_target[~focal_high].mean()
    rng = np.random.default_rng(20261203)
    null = np.empty(permutations)
    for index in range(permutations):
        permuted = rng.permutation(focal_high)
        null[index] = (
            neighbor_target[permuted].mean()
            - neighbor_target[~permuted].mean()
        )
    return float(observed), float((np.sum(null >= observed) + 1) / (permutations + 1))


def main() -> None:
    signatures = {size: load_frozen(size) for size in SIZES}
    all_signature_genes = set().union(*map(set, signatures.values()))
    pathway_genes = set(all_signature_genes)
    pathway_genes |= set(IMMUNE) | set(STROMAL) | set(ENDOTHELIAL)
    pathways = pd.read_csv(
        PATHWAY_GENES,
        sep="\t",
        usecols=lambda column: column in {"section", "donor", "spot", "barcode"}
        or column.upper() in pathway_genes,
    )
    signature_table = pd.read_csv(
        REGULATOR / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    )
    signature_genes = signature_table[
        signature_table["signature"].eq("FOXM1_activity_primary")
    ]["gene"].tolist()
    spots = pd.read_csv(SPOT_SCORES, sep="\t")
    spot_genes = pd.read_csv(
        SPOT_GENES,
        sep="\t",
        usecols=lambda column: column in {"section", "donor", "spot"}
        or column in signature_genes,
    )
    raw_signature_columns = [
        gene for gene in signature_genes if gene in spot_genes.columns
    ]
    spot_genes = spot_genes.rename(
        columns={gene: f"SIG__{gene}" for gene in raw_signature_columns}
    )
    present_signature = [f"SIG__{gene}" for gene in raw_signature_columns]
    merged = spots.merge(
        pathways.drop(columns=["donor"]),
        on=["section", "spot"],
        how="inner",
        validate="one_to_one",
    ).merge(
        spot_genes.drop(columns=["donor"]),
        on=["section", "spot"],
        how="inner",
        validate="one_to_one",
    )
    positions = {}
    for path in sorted(EXTRACTED.glob("*_tissue_positions_list.csv.gz")):
        section = path.name.removesuffix("_tissue_positions_list.csv.gz")
        frame = pd.read_csv(
            path,
            header=None,
            names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
        )
        positions[section] = frame[["barcode", "array_row", "array_col"]]
    section_rows = []
    spot_rows = []
    for section, frame in merged.groupby("section"):
        frame = frame.merge(
            positions[section],
            on="barcode",
            how="left",
            validate="one_to_one",
        )
        frame = frame[frame[["array_row", "array_col"]].notna().all(axis=1)].copy()
        frame = frame.reset_index(drop=True)
        z = frame[[gene for gene in all_signature_genes if gene in frame.columns]].apply(
            lambda column: (column - column.mean()) / column.std(ddof=0)
        )
        for size in SIZES:
            present = [gene for gene in signatures[size] if gene in z.columns]
            frame[f"FISUS{size}"] = z[present].mean(axis=1)
        signature_z = frame[present_signature].apply(
            lambda column: (column - column.mean()) / column.std(ddof=0)
        ).mean(axis=1)
        markers = {}
        for name, genes in {
            "immune": IMMUNE,
            "stromal": STROMAL,
            "endothelial": ENDOTHELIAL,
        }.items():
            present = [gene for gene in genes if gene in frame.columns]
            markers[name] = frame[present].apply(
                lambda column: (column - column.mean()) / column.std(ddof=0)
            ).mean(axis=1)
        design = add_constant(
            pd.DataFrame(
                {
                    "signature": signature_z,
                    "Epi": frame["Epi"],
                    **markers,
                }
            ),
            has_constant="add",
        )
        frame["K_FISUS_residual"] = OLS(frame["K"], design).fit().resid
        coordinates = frame[["array_row", "array_col"]].to_numpy(float)
        _, indices = cKDTree(coordinates).query(coordinates, k=min(7, len(frame)))
        if indices.ndim == 1:
            indices = indices[:, None]
        neighbors = indices[:, 1:]
        row = {
            "section": section,
            "donor": frame["donor"].iloc[0],
            "zone": frame["zone"].iloc[0],
            "n_spots": len(frame),
        }
        for size in SIZES:
            rho, p_value = spearmanr(frame[f"FISUS{size}"], frame["K_FISUS_residual"])
            enrichment, permutation_p = neighbor_enrichment(
                frame[f"FISUS{size}"].to_numpy(float),
                frame["K_FISUS_residual"].to_numpy(float),
                neighbors,
            )
            row[f"FISUS{size}_residual_K_rho"] = rho
            row[f"FISUS{size}_residual_K_p"] = p_value
            row[f"FISUS{size}_neighbor_enrichment"] = enrichment
            row[f"FISUS{size}_neighbor_p"] = permutation_p
        section_rows.append(row)
        for _, record in frame.iterrows():
            spot_rows.append(
                {
                    "section": section,
                    "donor": record["donor"],
                    "spot": record["spot"],
                    "K_FISUS_residual": record["K_FISUS_residual"],
                    "FISUS30": record["FISUS30"],
                    "FISUS40": record["FISUS40"],
                    "FISUS50": record["FISUS50"],
                }
            )
    sections = pd.DataFrame(section_rows)
    sections.to_csv(
        OUT / "GSE270678_FISUS_sections.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(spot_rows).to_csv(
        OUT / "GSE270678_FISUS_spots.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    donor = (
        sections.groupby("donor")
        .agg(
            n_sections=("section", "nunique"),
            **{
                column: (column, "mean")
                for column in sections.columns
                if column.endswith(("_residual_K_rho", "_neighbor_enrichment"))
            },
        )
        .reset_index()
    )
    donor.to_csv(
        OUT / "GSE270678_FISUS_donors.tsv",
        sep="\t",
        index=False,
    )
    test_rows = []
    for column in donor.columns:
        if not column.endswith(("_residual_K_rho", "_neighbor_enrichment")):
            continue
        values = donor[column].dropna().to_numpy()
        test = wilcoxon(values, alternative="two-sided", method="auto")
        test_rows.append(
            {
                "feature": column,
                "n_donors": len(values),
                "median": np.median(values),
                "positive_donors": int((values > 0).sum()),
                "negative_donors": int((values < 0).sum()),
                "wilcoxon_p": test.pvalue,
            }
        )
    tests = pd.DataFrame(test_rows)
    tests["FDR"] = multipletests(tests["wilcoxon_p"], method="fdr_bh")[1]
    tests.to_csv(
        OUT / "GSE270678_FISUS_donor_tests.tsv",
        sep="\t",
        index=False,
    )
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
