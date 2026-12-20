from __future__ import annotations

import sys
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
SOURCE = Path(fr"{os.environ['USERPROFILE']}\Desktop\outputs\1115paper1")
OUT = ROOT / "analysis"
sys.path[:0] = [str(REGULATOR), str(SOURCE / "scripts")]
import analysis_lib as ars  # noqa: E402


IMMUNE = ["PTPRC", "CD3D", "CD3E", "CD2", "CD14", "LYZ", "CD68"]
STROMAL = ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FN1", "ACTA2", "PDGFRB"]
ENDOTHELIAL = ["PECAM1", "VWF", "KDR", "EMCN"]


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
    rng = np.random.default_rng(20261202)
    null = np.empty(permutations)
    for index in range(permutations):
        permuted = rng.permutation(focal_high)
        null[index] = (
            neighbor_target[permuted].mean()
            - neighbor_target[~permuted].mean()
        )
    return float(observed), float((np.sum(null >= observed) + 1) / (permutations + 1))


def main() -> None:
    gene_sets = ars.read_gmt()
    ps_genes = [gene.upper() for gene in gene_sets["Protein Secretion"]]
    upr_genes = [gene.upper() for gene in gene_sets["Unfolded Protein Response"]]
    all_pathway_genes = set(ps_genes) | set(upr_genes)
    all_pathway_genes |= set(IMMUNE) | set(STROMAL) | set(ENDOTHELIAL)
    pathways = pd.read_csv(
        PATHWAY_GENES,
        sep="\t",
        usecols=lambda column: column in {"section", "donor", "spot", "barcode"}
        or column.upper() in all_pathway_genes,
    )
    spot_scores = pd.read_csv(SPOT_SCORES, sep="\t")
    signature_table = pd.read_csv(
        REGULATOR / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    )
    signature_genes = signature_table[
        signature_table["signature"].eq("FOXM1_activity_primary")
    ]["gene"].tolist()
    spot_genes = pd.read_csv(
        SPOT_GENES,
        sep="\t",
        usecols=lambda column: column in {"section", "donor", "spot"}
        or column in signature_genes,
    )
    present_ps = [gene for gene in ps_genes if gene in pathways.columns]
    present_upr = [gene for gene in upr_genes if gene in pathways.columns]
    raw_signature_columns = [
        gene for gene in signature_genes if gene in spot_genes.columns
    ]
    spot_genes = spot_genes.rename(
        columns={gene: f"SIG__{gene}" for gene in raw_signature_columns}
    )
    present_signature = [f"SIG__{gene}" for gene in raw_signature_columns]
    merged = spot_scores.merge(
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
    donor_spots = []
    for section, frame in merged.groupby("section"):
        frame = frame.merge(
            positions[section],
            on="barcode",
            how="left",
            validate="one_to_one",
        )
        frame = frame[frame[["array_row", "array_col"]].notna().all(axis=1)].copy()
        frame = frame.reset_index(drop=True)
        z = frame[present_ps + present_upr].apply(
            lambda column: (column - column.mean()) / column.std(ddof=0)
        )
        frame["PS"] = z[present_ps].mean(axis=1)
        frame["UPR"] = z[present_upr].mean(axis=1)
        frame["PS_UPR"] = (frame["PS"] + frame["UPR"]) / 2
        marker_scores = {}
        for name, genes in {
            "immune": IMMUNE,
            "stromal": STROMAL,
            "endothelial": ENDOTHELIAL,
        }.items():
            present = [gene for gene in genes if gene in frame.columns]
            marker_z = frame[present].apply(
                lambda column: (column - column.mean()) / column.std(ddof=0)
            ).mean(axis=1)
            marker_scores[name] = marker_z
        signature_z = frame[present_signature].apply(
            lambda column: (column - column.mean()) / column.std(ddof=0)
        ).mean(axis=1)
        design = add_constant(
            pd.DataFrame(
                {
                    "signature": signature_z,
                    "Epi": frame["Epi"],
                    **marker_scores,
                }
            ),
            has_constant="add",
        )
        frame["K_secretory_independent_residual"] = OLS(frame["K"], design).fit().resid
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
        for feature in ["PS", "UPR", "PS_UPR"]:
            rho, p_value = spearmanr(
                frame[feature],
                frame["K_secretory_independent_residual"],
            )
            enrichment, permutation_p = neighbor_enrichment(
                frame[feature].to_numpy(float),
                frame["K_secretory_independent_residual"].to_numpy(float),
                neighbors,
            )
            row[f"{feature}_residual_K_rho"] = rho
            row[f"{feature}_residual_K_p"] = p_value
            row[f"{feature}_high_residual_K_neighbor"] = enrichment
            row[f"{feature}_high_residual_K_neighbor_p"] = permutation_p
        section_rows.append(row)
        for _, record in frame.iterrows():
            donor_spots.append(
                {
                    "section": section,
                    "donor": record["donor"],
                    "spot": record["spot"],
                    "K": record["K"],
                    "K_secretory_independent_residual": record[
                        "K_secretory_independent_residual"
                    ],
                    "PS": record["PS"],
                    "UPR": record["UPR"],
                    "PS_UPR": record["PS_UPR"],
                }
            )
    sections = pd.DataFrame(section_rows)
    sections.to_csv(
        OUT / "GSE270678_secretory_UPR_sections.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(donor_spots).to_csv(
        OUT / "GSE270678_secretory_UPR_spots.tsv.gz",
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
                if column.endswith(("_residual_K_rho", "_neighbor"))
            },
        )
        .reset_index()
    )
    donor.to_csv(
        OUT / "GSE270678_secretory_UPR_donors.tsv",
        sep="\t",
        index=False,
    )
    tests = []
    for column in donor.columns:
        if not column.endswith(("_residual_K_rho", "_neighbor")):
            continue
        values = donor[column].dropna().to_numpy()
        if len(values) < 5:
            continue
        test = wilcoxon(values, alternative="two-sided", method="auto")
        tests.append(
            {
                "feature": column,
                "n_donors": len(values),
                "median": np.median(values),
                "mean": np.mean(values),
                "positive_donors": int((values > 0).sum()),
                "negative_donors": int((values < 0).sum()),
                "wilcoxon_p": test.pvalue,
            }
        )
    tests = pd.DataFrame(tests)
    tests["FDR"] = multipletests(tests["wilcoxon_p"], method="fdr_bh")[1]
    tests.to_csv(
        OUT / "GSE270678_secretory_UPR_donor_tests.tsv",
        sep="\t",
        index=False,
    )
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
