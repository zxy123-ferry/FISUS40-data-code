from __future__ import annotations

import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests


ROOT = Path(fr"{os.environ['USERPROFILE']}\Desktop\outputs\revision_v17_novelty_20261125")
ADV = Path(fr"{os.environ['USERPROFILE']}\Desktop\outputs\advanced_drylab_20261125")
REG = Path(fr"{os.environ['USERPROFILE']}\Desktop\outputs\regulator_analysis_20261123")
SOURCE = Path(fr"{os.environ['USERPROFILE']}\Desktop\outputs\1115paper1")
OUT = ROOT / "analysis"
DATA = ROOT / "data" / "spatial"
GSE270678 = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\dataset_expansion_20261121"
    r"\spatial_round10\extracted\GSE270678"
)
GSE270678_SPOTS = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\dataset_expansion_20261121"
    r"\spatial_round10\analysis\GSE270678_spot_scores.tsv"
)
sys.path[:0] = [
    str(ROOT / "scripts"),
    str(ADV / "scripts"),
    str(REG),
    str(SOURCE / "scripts"),
]
import analysis_lib as ars  # noqa: E402
import novelty_bulk_analysis as nb  # noqa: E402


TLS = ["CXCL13", "LTB", "MS4A1", "CR2", "FDCSP", "CCL19", "CCL21", "ACKR4"]
DC = ["CD1C", "CLEC9A", "LAMP3", "CCR7", "CD83", "ID2"]
MACROPHAGE = ["SPP1", "APOE", "C1QA", "C1QB", "CD68", "LYZ"]
STROMAL_INTERFACE = ["COL1A1", "COL3A1", "FN1", "INHBA", "POSTN", "FAP", "GREM1"]
TUMOR_CORE = ["EPCAM", "KRT8", "KRT18", "MKI67", "TOP2A"]


def selected_genes(gene_sets, reference_genes):
    fisus = pd.read_csv(
        ADV / "analysis" / "FISUS40_frozen_genes.tsv", sep="\t"
    )["gene"].tolist()
    signature = pd.read_csv(
        REG / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    )
    foxm1 = signature[
        signature["signature"].eq("FOXM1_activity_primary")
    ]["gene"].tolist()
    return sorted(
        set(reference_genes)
        | set(fisus)
        | set(foxm1)
        | set(gene_sets["Glycolysis"])
        | set(gene_sets["CELL_CYCLE"])
        | set(nb.AXIS)
        | set(nb.PLASMA)
        | set(nb.CHIEF)
        | set(nb.B_CELL)
        | set(nb.T_CELL)
        | set(nb.MYELOID)
        | set(nb.CAF)
        | set(nb.ENDOTHELIAL)
        | set(nb.EPITHELIAL)
        | set(TLS)
        | set(DC)
        | set(MACROPHAGE)
        | set(STROMAL_INTERFACE)
        | set(TUMOR_CORE)
    )


def build_reference_deconvolution():
    profiles = pd.read_csv(
        OUT / "GSE167297_celltype_pseudobulk_cpm.tsv.gz",
        sep="\t",
        index_col=0,
    )
    profiles.index = profiles.index.astype(str).str.upper()
    profiles = profiles.groupby(level=0).mean()
    log_profiles = np.log1p(profiles)
    variability = log_profiles.max(axis=1) - log_profiles.min(axis=1)
    selected = []
    for cell_type in profiles.columns:
        ranked = log_profiles[cell_type].sort_values(ascending=False)
        selected += ranked.head(30).index.tolist()
    selected = sorted(set(selected) | set(
        variability.sort_values(ascending=False).head(80).index
    ))
    ref = profiles.loc[selected]
    ref = ref.div(ref.sum(axis=0), axis=1)
    return ref, selected


def load_positions(path: Path) -> pd.DataFrame:
    if path.name.endswith(".gz"):
        opener = gzip.open
        handle = opener(path, "rt", encoding="utf-8", errors="replace")
        frame = pd.read_csv(
            handle,
            header=None,
            names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
        )
        handle.close()
    else:
        frame = pd.read_csv(
            path,
            header=None,
            names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
        )
    return frame.set_index("barcode")


def read_spatial_counts(path: Path, wanted: set[str]):
    loaded = np.load(path, allow_pickle=True)
    barcodes = loaded["barcodes"].astype(str)
    genes = loaded["genes"].astype(str)
    counts = pd.DataFrame(
        loaded["counts"],
        index=barcodes,
        columns=genes,
    )
    keep = [gene for gene in genes if gene in wanted]
    counts = counts[keep]
    totals = loaded["totals"].astype(float)
    return barcodes, counts, totals


def state_scores(z: pd.DataFrame, gene_sets, fisus, foxm1):
    scores = pd.DataFrame(index=z.columns)
    scores["FISUS40"] = nb.mean_score(z, fisus)
    scores["G"] = nb.mean_score(z, gene_sets["Glycolysis"])
    scores["C"] = nb.mean_score(z, gene_sets["CELL_CYCLE"])
    scores["K"] = np.minimum(scores["G"], scores["C"])
    scores["FOXM1_signature"] = nb.mean_score(z, foxm1)
    scores["Epi"] = nb.mean_score(z, nb.EPITHELIAL)
    scores["plasma"] = nb.mean_score(z, nb.PLASMA)
    scores["chief"] = nb.mean_score(z, nb.CHIEF)
    scores["B_cell"] = nb.mean_score(z, nb.B_CELL)
    scores["T_cell"] = nb.mean_score(z, nb.T_CELL)
    scores["myeloid"] = nb.mean_score(z, nb.MYELOID)
    scores["CAF"] = nb.mean_score(z, nb.CAF)
    scores["endothelial"] = nb.mean_score(z, nb.ENDOTHELIAL)
    scores["TLS"] = nb.mean_score(z, TLS)
    scores["DC"] = nb.mean_score(z, DC)
    scores["macrophage"] = nb.mean_score(z, MACROPHAGE)
    scores["stromal_interface"] = nb.mean_score(z, STROMAL_INTERFACE)
    scores["tumor_core"] = nb.mean_score(z, TUMOR_CORE)
    return scores


def deconvolve(counts: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    genes = ref.index.intersection(counts.columns)
    ref_matrix = ref.loc[genes].to_numpy(float)
    values = counts[genes].to_numpy(float)
    proportions = np.zeros((len(values), ref.shape[1]), dtype=float)
    for index, row in enumerate(values):
        total = row.sum()
        if total <= 0:
            continue
        weights, _ = nnls(ref_matrix, row / total)
        if weights.sum() > 0:
            proportions[index] = weights / weights.sum()
    return pd.DataFrame(
        proportions,
        index=counts.index,
        columns=ref.columns,
    )


def spatial_null(
    values: np.ndarray,
    target: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    permutations: int = 1000,
    seed: int = 20261331,
) -> tuple[float, float, float]:
    observed = spearmanr(values, target).statistic
    block_size = 8
    block = (
        (rows - rows.min()) // block_size
    ) * 1000 + ((cols - cols.min()) // block_size)
    groups = [np.where(block == value)[0] for value in np.unique(block)]
    rng = np.random.default_rng(seed)
    pooled_offsets = np.concatenate(groups)
    null = []
    for _ in range(permutations):
        order = rng.permutation(pooled_offsets)
        shuffled = np.empty_like(values)
        cursor = 0
        for group in groups:
            shuffled[group] = values[order[cursor:cursor + len(group)]]
            cursor += len(group)
        null.append(spearmanr(shuffled, target).statistic)
    null = np.asarray(null, dtype=float)
    return (
        float(observed),
        float((np.sum(null >= observed) + 1) / (permutations + 1)),
        float((observed - null.mean()) / null.std(ddof=1)),
    )


def neighbor_enrichment(
    focal: np.ndarray,
    target: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    threshold: float,
    k: int,
) -> tuple[float, float]:
    coordinates = np.column_stack([rows, cols])
    _, indices = cKDTree(coordinates).query(
        coordinates, k=min(k + 1, len(coordinates))
    )
    if indices.ndim == 1:
        indices = indices[:, None]
    neighbors = indices[:, 1:]
    high = focal >= np.quantile(focal, threshold)
    target_high = target >= np.quantile(target, threshold)
    neighbor_target = target_high[neighbors].mean(axis=1)
    observed = neighbor_target[high].mean() - neighbor_target[~high].mean()
    block_size = 8
    block = (
        (rows - rows.min()) // block_size
    ) * 1000 + ((cols - cols.min()) // block_size)
    groups = [np.where(block == value)[0] for value in np.unique(block)]
    rng = np.random.default_rng(20261332 + int(threshold * 100) + k)
    null = []
    pooled = np.concatenate(groups)
    for _ in range(500):
        order = rng.permutation(pooled)
        shuffled = np.empty_like(high)
        cursor = 0
        for group in groups:
            shuffled[group] = high[order[cursor:cursor + len(group)]]
            cursor += len(group)
        null.append(
            neighbor_target[shuffled].mean()
            - neighbor_target[~shuffled].mean()
        )
    p = float((np.sum(np.asarray(null) >= observed) + 1) / 501)
    return float(observed), p


def residual_models(frame: pd.DataFrame, proportions: pd.DataFrame):
    base_covariates = frame[
        ["FOXM1_signature", "Epi", "T_cell", "CAF", "endothelial"]
    ].copy()
    composition_covariates = pd.concat(
        [
            base_covariates,
            proportions.add_prefix("prop_"),
            frame[["plasma", "chief", "B_cell", "myeloid"]],
        ],
        axis=1,
    )
    ecotype_covariates = pd.concat(
        [
            base_covariates,
            frame[["TLS", "DC", "macrophage", "stromal_interface", "tumor_core"]],
        ],
        axis=1,
    )
    full_covariates = pd.concat(
        [
            composition_covariates,
            frame[["TLS", "DC", "macrophage", "stromal_interface", "tumor_core"]],
        ],
        axis=1,
    )
    results = {}
    for name, covariates in {
        "base": base_covariates,
        "composition": composition_covariates,
        "ecotype": ecotype_covariates,
        "full": full_covariates,
    }.items():
        design = sm.add_constant(covariates, has_constant="add")
        results[name] = sm.OLS(frame["K"], design).fit().resid
    return results


def process_section(
    spatial_scope: str,
    section: str,
    donor: str,
    h5_path: Path,
    npz_path: Path,
    positions_path: Path,
    wanted_genes: set[str],
    ref: pd.DataFrame,
    gene_sets,
    fisus,
    foxm1,
):
    barcodes, counts, totals = read_spatial_counts(npz_path, wanted_genes)
    positions = load_positions(positions_path).reindex(barcodes)
    valid = positions["in_tissue"].eq(1).to_numpy() & (totals >= 500)
    counts = counts.loc[valid]
    totals = totals[valid]
    positions = positions.loc[valid]
    expression = np.log1p(counts.div(np.maximum(totals, 1), axis=0) * 1e6)
    z = nb.zscore_rows(expression.T).T
    scores = state_scores(z.T, gene_sets, fisus, foxm1)
    proportions = deconvolve(counts, ref)
    frame = scores.join(proportions.add_prefix("prop_"), how="inner")
    residuals = residual_models(frame, proportions)
    result = {
        "cohort": spatial_scope,
        "section": section,
        "donor": donor,
        "n_spots": len(frame),
        "median_counts": float(np.median(totals)),
    }
    for name, residual in residuals.items():
        rho, p = spearmanr(frame["FISUS40"], residual)
        result[f"{name}_rho"] = rho
        result[f"{name}_p"] = p
    observed, null_p, null_z = spatial_null(
        frame["FISUS40"].to_numpy(float),
        residuals["full"].to_numpy(float),
        positions["array_row"].to_numpy(float),
        positions["array_col"].to_numpy(float),
    )
    result["spatial_blockshift_rho"] = observed
    result["spatial_blockshift_p"] = null_p
    result["spatial_blockshift_z"] = null_z
    for threshold in [0.10, 0.15, 0.20, 0.25]:
        for k in [6, 18, 36]:
            enrichment, p = neighbor_enrichment(
                frame["FISUS40"].to_numpy(float),
                residuals["full"].to_numpy(float),
                positions["array_row"].to_numpy(float),
                positions["array_col"].to_numpy(float),
                threshold,
                k,
            )
            result[f"neighbor_t{int(threshold*100)}_k{k}"] = enrichment
            result[f"neighbor_t{int(threshold*100)}_k{k}_p"] = p
    spot_frame = frame[
        [
            "FISUS40",
            "G",
            "C",
            "K",
            "FOXM1_signature",
            "Epi",
            "plasma",
            "chief",
            "B_cell",
            "T_cell",
            "myeloid",
            "CAF",
            "endothelial",
            "TLS",
            "DC",
            "macrophage",
            "stromal_interface",
            "tumor_core",
        ]
    ].copy()
    spot_frame["full_residual_K"] = residuals["full"]
    spot_frame["cohort"] = spatial_scope
    spot_frame["section"] = section
    spot_frame["donor"] = donor
    spot_frame["array_row"] = positions["array_row"]
    spot_frame["array_col"] = positions["array_col"]
    return result, spot_frame.reset_index(names="barcode")


def discover_sections(spatial_scope: str):
    if spatial_scope == "GSE270678":
        section_donor = (
            pd.read_csv(GSE270678_SPOTS, sep="\t", usecols=["section", "donor"])
            .drop_duplicates()
            .set_index("section")["donor"]
            .to_dict()
        )
        for path in sorted(GSE270678.glob("*_filtered_feature_bc_matrix.h5")):
            section = path.name.removesuffix("_filtered_feature_bc_matrix.h5")
            positions = GSE270678 / f"{section}_tissue_positions_list.csv.gz"
            if not positions.exists():
                positions = GSE270678 / f"{section}_tissue_positions_list.csv"
            yield section, section_donor.get(section, section.split("_")[1]), path, positions
    else:
        base = DATA / "GSE251950"
        for path in sorted(base.rglob("*_filtered_feature_bc_matrix.h5")):
            section = path.parent.name
            if path.name.startswith("20_00331"):
                section_id = "20_00331"
            elif path.name.startswith("21_"):
                section_id = "_".join(path.name.split("_")[:2])
            else:
                section_id = section
            donor = section_id.split("_")[0] + "_" + section_id.split("_")[1]
            positions = next(path.parent.glob("*_tissue_positions_list.csv"))
            yield section_id, donor, path, positions


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gene_sets = ars.read_gmt()
    fisus = pd.read_csv(
        ADV / "analysis" / "FISUS40_frozen_genes.tsv", sep="\t"
    )["gene"].tolist()
    signature = pd.read_csv(
        REG / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    )
    foxm1 = signature[
        signature["signature"].eq("FOXM1_activity_primary")
    ]["gene"].tolist()
    ref, ref_genes = build_reference_deconvolution()
    wanted = set(selected_genes(gene_sets, ref_genes))
    section_rows = []
    spot_frames = []
    for spatial_scope in ["GSE270678", "GSE251950"]:
        for section, donor, h5_path, positions_path in discover_sections(
            spatial_scope
        ):
            print(spatial_scope, section, donor, flush=True)
            result, spots = process_section(
                spatial_scope,
                section,
                donor,
                h5_path,
                ROOT / "data" / "spatial_npz" / spatial_scope / f"{section}.npz",
                positions_path,
                wanted,
                ref,
                gene_sets,
                fisus,
                foxm1,
            )
            section_rows.append(result)
            spot_frames.append(spots)
    sections = pd.DataFrame(section_rows)
    sections.to_csv(OUT / "spatial_v17_sections.tsv", sep="\t", index=False)
    spots = pd.concat(spot_frames, ignore_index=True)
    spots.to_csv(
        OUT / "spatial_v17_spots.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    donor_rows = []
    for (spatial_scope, donor), frame in sections.groupby(["cohort", "donor"]):
        donor_rows.append(
            {
                "cohort": spatial_scope,
                "donor": donor,
                "n_sections": len(frame),
                "n_spots": int(frame["n_spots"].sum()),
                **{
                    f"{column}_mean": frame[column].mean()
                    for column in frame.columns
                    if column.endswith("_rho")
                },
                "spatial_blockshift_p_median": frame["spatial_blockshift_p"].median(),
                "neighbor_t20_k6_mean": frame["neighbor_t20_k6"].mean(),
            }
        )
    donors = pd.DataFrame(donor_rows)
    donors.to_csv(OUT / "spatial_v17_donors.tsv", sep="\t", index=False)
    tests = []
    for spatial_scope, frame in donors.groupby("cohort"):
        for metric in [
            "base_rho_mean",
            "composition_rho_mean",
            "ecotype_rho_mean",
            "full_rho_mean",
            "neighbor_t20_k6_mean",
        ]:
            values = frame[metric].dropna().to_numpy(float)
            if len(values) < 3:
                continue
            test = wilcoxon(values, alternative="two-sided", method="auto")
            tests.append(
                {
                    "cohort": spatial_scope,
                    "metric": metric,
                    "n_donors": len(values),
                    "median": float(np.median(values)),
                    "positive_donors": int((values > 0).sum()),
                    "wilcoxon_p": float(test.pvalue),
                }
            )
    tests_frame = pd.DataFrame(tests)
    tests_frame["FDR"] = multipletests(
        tests_frame["wilcoxon_p"], method="fdr_bh"
    )[1]
    tests_frame.to_csv(OUT / "spatial_v17_donor_tests.tsv", sep="\t", index=False)
    sensitivity = sections.melt(
        id_vars=["cohort", "section", "donor"],
        value_vars=[
            column
            for column in sections.columns
            if column.startswith("neighbor_t")
            and not column.endswith("_p")
        ],
        var_name="neighborhood_definition",
        value_name="enrichment",
    )
    sensitivity.to_csv(
        OUT / "spatial_v17_neighborhood_sensitivity.tsv",
        sep="\t",
        index=False,
    )
    print(tests_frame.to_string(index=False))


if __name__ == "__main__":
    main()
