from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests


ROOT = Path(fr"{os.environ['USERPROFILE']}\Desktop\outputs\advanced_drylab_20261125")
SPATIAL = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\dataset_expansion_20261121"
    r"\spatial_round10"
)
SPOT_SCORES = SPATIAL / "analysis" / "GSE270678_spot_scores.tsv"
SPOT_GENES = ROOT / "analysis" / "GSE270678_spot_selected_genes.tsv.gz"
EXTRACTED = SPATIAL / "extracted" / "GSE270678"
REGULATOR = Path(fr"{os.environ['USERPROFILE']}\Desktop\outputs\regulator_analysis_20261123")
SOURCE = Path(fr"{os.environ['USERPROFILE']}\Desktop\outputs\1115paper1")
OUT = ROOT / "analysis"
sys.path[:0] = [str(REGULATOR), str(SOURCE / "scripts")]
import analysis_lib as ars  # noqa: E402


def zscore(values: np.ndarray) -> np.ndarray:
    standard_deviation = values.std(ddof=0)
    if not np.isfinite(standard_deviation) or standard_deviation == 0:
        return np.zeros_like(values)
    return (values - values.mean()) / standard_deviation


def high_low_masks(values: np.ndarray, fraction: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(values, kind="mergesort")
    count = max(1, int(np.ceil(len(values) * fraction)))
    low = np.zeros(len(values), dtype=bool)
    high = np.zeros(len(values), dtype=bool)
    low[order[:count]] = True
    high[order[-count:]] = True
    return high, low


def position_frame(section: str) -> pd.DataFrame:
    path = EXTRACTED / f"{section}_tissue_positions_list.csv.gz"
    frame = pd.read_csv(
        path,
        header=None,
        names=[
            "barcode",
            "in_tissue",
            "array_row",
            "array_col",
            "pxl_row",
            "pxl_col",
        ],
    )
    return frame


def neighborhood_enrichment(
    values: np.ndarray,
    neighbors: np.ndarray,
    high_fraction: float,
    rng: np.random.Generator,
    permutations: int = 500,
) -> tuple[float, float, float]:
    high, low = high_low_masks(values, high_fraction)
    neighbor_high = high[neighbors].mean(axis=1)
    observed = neighbor_high[high].mean() - neighbor_high[low].mean()
    null = np.empty(permutations)
    for index in range(permutations):
        permuted = rng.permutation(high)
        permuted_neighbor = permuted[neighbors].mean(axis=1)
        null[index] = (
            permuted_neighbor[permuted].mean()
            - permuted_neighbor[~permuted].mean()
        )
    p_value = (np.sum(null >= observed) + 1) / (permutations + 1)
    return float(observed), float(p_value), float(high.mean())


def cross_neighborhood(
    focal: np.ndarray,
    target: np.ndarray,
    neighbors: np.ndarray,
    rng: np.random.Generator,
    permutations: int = 500,
) -> tuple[float, float]:
    focal_high, _ = high_low_masks(focal, 0.2)
    target_high, _ = high_low_masks(target, 0.2)
    neighbor_target = target_high[neighbors].mean(axis=1)
    observed = neighbor_target[focal_high].mean() - neighbor_target[~focal_high].mean()
    null = np.empty(permutations)
    for index in range(permutations):
        permuted = rng.permutation(focal_high)
        null[index] = (
            neighbor_target[permuted].mean()
            - neighbor_target[~permuted].mean()
        )
    return float(observed), float((np.sum(null >= observed) + 1) / (permutations + 1))


def morans_i(values: np.ndarray, neighbors: np.ndarray) -> float:
    centered = values - values.mean()
    denominator = np.mean(centered**2)
    if denominator <= 0 or not np.isfinite(denominator):
        return np.nan
    numerator = np.mean(centered * centered[neighbors].mean(axis=1))
    return float(numerator / denominator)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gene_sets = ars.read_gmt()
    signature_table = pd.read_csv(
        REGULATOR / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    )
    signature_genes = signature_table[
        signature_table["signature"].eq("FOXM1_activity_primary")
    ]["gene"].tolist()
    needed = set(
        ["section", "donor", "spot", "barcode", "FOXM1", "E2F1", "LDHA", "PKM"]
    ) | set(signature_genes)
    genes = pd.read_csv(SPOT_GENES, sep="\t", usecols=lambda column: column in needed)
    spot_scores = pd.read_csv(SPOT_SCORES, sep="\t")
    merged = spot_scores.merge(
        genes,
        on=["section", "donor", "spot"],
        how="inner",
        validate="one_to_one",
    )
    available_signature = [gene for gene in signature_genes if gene in merged.columns]
    z_columns = {}
    for gene in available_signature:
        z_columns[gene] = zscore(merged[gene].to_numpy())
    signature_z = pd.DataFrame(z_columns).mean(axis=1).to_numpy()
    merged["signature_z"] = signature_z
    for gene in ["FOXM1", "E2F1", "LDHA", "PKM"]:
        merged[f"{gene}_z_section"] = (
            merged.groupby("section")[gene].transform(
                lambda values: (values - values.mean()) / values.std(ddof=0)
            )
        )

    section_rows = []
    rng = np.random.default_rng(20261125)
    for section, frame in merged.groupby("section"):
        frame = frame.copy().reset_index(drop=True)
        positions = position_frame(section)
        frame = frame.merge(
            positions[["barcode", "array_row", "array_col", "pxl_row", "pxl_col"]],
            on="barcode",
            how="left",
            validate="one_to_one",
        )
        valid = frame[["array_row", "array_col"]].notna().all(axis=1)
        frame = frame[valid].reset_index(drop=True)
        coordinates = frame[["array_row", "array_col"]].to_numpy(float)
        tree = cKDTree(coordinates)
        _, indices = tree.query(coordinates, k=min(7, len(frame)))
        if indices.ndim == 1:
            indices = indices[:, None]
        neighbors = indices[:, 1:]
        row = {
            "section": section,
            "donor": frame["donor"].iloc[0],
            "zone": frame["zone"].iloc[0],
            "n_spots": len(frame),
            "n_donors": 1,
        }
        for metric in ["FOXM1_z_section", "E2F1_z_section", "LDHA_z_section", "signature_z", "K"]:
            values = frame[metric].to_numpy(float)
            enrichment, permutation_p, high_fraction = neighborhood_enrichment(
                values, neighbors, 0.2, rng
            )
            row[f"{metric}_neighbor_difference"] = enrichment
            row[f"{metric}_neighbor_permutation_p"] = permutation_p
            row[f"{metric}_high_fraction"] = high_fraction
            row[f"{metric}_morans_I"] = morans_i(values, neighbors)
        for target in ["E2F1_z_section", "LDHA_z_section"]:
            difference, p_value = cross_neighborhood(
                frame["FOXM1_z_section"].to_numpy(float),
                frame[target].to_numpy(float),
                neighbors,
                rng,
            )
            row[f"FOXM1_high_{target}_neighbor_difference"] = difference
            row[f"FOXM1_high_{target}_permutation_p"] = p_value
        edge = frame["zone"].eq("edge").to_numpy()
        if edge.sum():
            edge_coordinates = coordinates[edge]
            distance_to_edge, _ = cKDTree(edge_coordinates).query(coordinates)
            for metric in ["FOXM1_z_section", "signature_z", "K"]:
                metric_values = frame[metric].to_numpy(float)
                row[f"{metric}_distance_to_edge_rho"] = (
                    spearmanr(metric_values, distance_to_edge).statistic
                    if np.unique(metric_values).size > 1
                    and np.unique(distance_to_edge).size > 1
                    else np.nan
                )
        epi_high = frame["Epi"].to_numpy(float) >= np.quantile(
            frame["Epi"].to_numpy(float), 0.75
        )
        epi_low = frame["Epi"].to_numpy(float) <= np.quantile(
            frame["Epi"].to_numpy(float), 0.25
        )
        boundary = epi_high & epi_low[neighbors].any(axis=1)
        if boundary.any():
            interface_distance, _ = cKDTree(coordinates[boundary]).query(coordinates)
            for metric in ["FOXM1_z_section", "signature_z", "K"]:
                metric_values = frame[metric].to_numpy(float)
                row[f"{metric}_distance_to_epithelial_interface_rho"] = (
                    spearmanr(metric_values, interface_distance).statistic
                    if np.unique(metric_values).size > 1
                    and np.unique(interface_distance).size > 1
                    else np.nan
                )
        section_rows.append(row)
        print(section, len(frame))
    section_table = pd.DataFrame(section_rows)
    section_table.to_csv(
        OUT / "GSE270678_spatial_neighborhood_sections.tsv", sep="\t", index=False
    )
    donor_table = (
        section_table.groupby("donor")
        .agg(
            n_sections=("section", "nunique"),
            **{
                column: (column, "mean")
                for column in section_table.columns
                if column.startswith(
                    (
                        "FOXM1_",
                        "E2F1_",
                        "LDHA_",
                        "signature_",
                        "K_",
                    )
                )
                and column.endswith(("difference", "I", "rho"))
            },
        )
        .reset_index()
    )
    donor_table.to_csv(
        OUT / "GSE270678_spatial_neighborhood_donors.tsv", sep="\t", index=False
    )
    summary_rows = []
    donor_test_rows = []
    rng = np.random.default_rng(20261127)
    for column in donor_table.columns:
        if column in {"donor", "n_sections"}:
            continue
        values = donor_table[column].dropna().to_numpy()
        if len(values) == 0:
            continue
        test = wilcoxon(values, alternative="two-sided", method="auto")
        bootstrap_medians = np.array(
            [
                np.median(rng.choice(values, len(values), replace=True))
                for _ in range(10_000)
            ]
        )
        leave_one_out = np.array(
            [np.median(np.delete(values, index)) for index in range(len(values))]
        )
        summary_rows.append(
            {
                "metric": column,
                "n_donors": len(values),
                "median": float(np.median(values)),
                "positive_donors": int((values > 0).sum()),
                "negative_donors": int((values < 0).sum()),
                "min": float(values.min()),
                "max": float(values.max()),
            }
        )
        donor_test_rows.append(
            {
                "metric": column,
                "n_donors": len(values),
                "median": float(np.median(values)),
                "mean": float(values.mean()),
                "median_bootstrap_ci_low": float(
                    np.quantile(bootstrap_medians, 0.025)
                ),
                "median_bootstrap_ci_high": float(
                    np.quantile(bootstrap_medians, 0.975)
                ),
                "wilcoxon_p": float(test.pvalue),
                "positive_donors": int((values > 0).sum()),
                "negative_donors": int((values < 0).sum()),
                "leave_one_donor_out_median_min": float(leave_one_out.min()),
                "leave_one_donor_out_median_max": float(leave_one_out.max()),
                "leave_one_donor_out_all_same_sign": bool(
                    np.all(leave_one_out > 0) or np.all(leave_one_out < 0)
                ),
            }
        )
    donor_tests = pd.DataFrame(donor_test_rows)
    donor_tests["FDR"] = multipletests(
        donor_tests["wilcoxon_p"].fillna(1),
        method="fdr_bh",
    )[1]
    donor_tests.to_csv(
        OUT / "GSE270678_spatial_donor_level_tests.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(summary_rows).to_csv(
        OUT / "GSE270678_spatial_neighborhood_donor_summary.tsv",
        sep="\t",
        index=False,
    )
    print("Sections", len(section_table), "donors", donor_table["donor"].nunique())


if __name__ == "__main__":
    main()
