from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon


WORKSPACE = Path(
    os.environ.get("FISUS40_WORKSPACE", Path.home() / "FISUS40_WORKSPACE")
)
SPOTS = (
    WORKSPACE
    / "outputs"
    / "FISUS40_V19_Review_Corrections_20261126"
    / "analysis"
    / "general"
    / "spatial_v17_spots.tsv.gz"
)
NPZ_ROOT = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\revision_v17_novelty_20261125"
    r"\data\spatial_npz"
)
SOURCE_SCRIPTS = Path(fr"{os.environ['USERPROFILE']}\Desktop\outputs\1115paper1\scripts")
FISUS_PATH = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\advanced_drylab_20261125"
    r"\analysis\FISUS40_frozen_genes.tsv"
)
OUT = Path(__file__).resolve().parent / "analysis"

sys.path.insert(0, str(SOURCE_SCRIPTS))
import analysis_lib as ars  # noqa: E402


SCALES = (1, 7, 19, 37)
N_CENTERS_PER_STATE = 40
NULL_PERMUTATIONS = 300
BOOTSTRAP_DRAWS = 20000
SEED = 2026112601

PLASMA = ["MZB1", "JCHAIN", "DERL3", "SDC1", "TNFRSF17", "IGHG1", "IGKC", "XBP1"]
CHIEF = ["PGC", "GIF", "MUC6", "ATP4A", "ATP4B", "CHIA"]
B_CELL = ["MS4A1", "CD79A", "CD79B", "BANK1", "PAX5"]
T_CELL = ["CD3D", "CD3E", "CD2", "TRAC", "IL7R"]
MYELOID = ["LYZ", "CD68", "CD14", "C1QA", "C1QB", "AIF1"]
CAF = ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FN1", "ACTA2", "PDGFRB"]
ENDOTHELIAL = ["PECAM1", "VWF", "KDR", "EMCN"]
EPITHELIAL = ["EPCAM", "KRT7", "KRT8", "KRT18", "KRT19"]
TLS = ["CXCL13", "LTB", "MS4A1", "CR2", "FDCSP", "CCL19", "CCL21", "ACKR4"]
DC = ["CD1C", "CLEC9A", "LAMP3", "CCR7", "CD83", "ID2"]
MACROPHAGE = ["SPP1", "APOE", "C1QA", "C1QB", "CD68", "LYZ"]
STROMAL_INTERFACE = ["COL1A1", "COL3A1", "FN1", "INHBA", "POSTN", "FAP", "GREM1"]
TUMOR_CORE = ["EPCAM", "KRT8", "KRT18", "MKI67", "TOP2A"]
FOXM1_SIGNATURE_FILE = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\regulator_analysis_20261123"
    r"\signature_analysis\FOXM1_activity_signature_genes.tsv"
)


def derive_state(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(
        np.select(
            [
                frame["G"].gt(0) & frame["C"].gt(0),
                frame["G"].gt(0) & frame["C"].le(0),
                frame["G"].le(0) & frame["C"].gt(0),
            ],
            ["G+C+", "G+C-", "G-C+"],
            default="G-C-",
        ),
        index=frame.index,
        dtype="object",
    )


def score_module(z: pd.DataFrame, genes: Iterable[str]) -> pd.Series:
    present = [gene for gene in genes if gene in z.columns]
    if not present:
        return pd.Series(np.nan, index=z.index)
    return z[present].mean(axis=1)


def zscore_patches(expression: pd.DataFrame) -> pd.DataFrame:
    return (
        expression.sub(expression.mean(axis=0), axis=1)
        .div(expression.std(axis=0).replace(0, np.nan), axis=1)
        .fillna(0)
    )


def module_scores(
    z: pd.DataFrame,
    gene_sets: dict[str, list[str]],
    fisus: list[str],
    foxm1: list[str],
) -> pd.DataFrame:
    scores = pd.DataFrame(index=z.index)
    scores["G"] = score_module(z, gene_sets["Glycolysis"])
    scores["C"] = score_module(z, gene_sets["CELL_CYCLE"])
    scores["K"] = np.minimum(scores["G"], scores["C"])
    scores["FISUS40"] = score_module(z, fisus)
    for name, genes in {
        "FOXM1_signature": foxm1,
        "Epi": EPITHELIAL,
        "plasma": PLASMA,
        "chief": CHIEF,
        "B_cell": B_CELL,
        "T_cell": T_CELL,
        "myeloid": MYELOID,
        "CAF": CAF,
        "endothelial": ENDOTHELIAL,
        "TLS": TLS,
        "DC": DC,
        "macrophage": MACROPHAGE,
        "stromal_interface": STROMAL_INTERFACE,
        "tumor_core": TUMOR_CORE,
    }.items():
        scores[name] = score_module(z, genes)
    scores["state"] = derive_state(scores)
    return scores


def adjusted_fisus(frame: pd.DataFrame) -> pd.Series:
    covariates = [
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
    values = frame[covariates].copy()
    values = values.loc[:, values.std(axis=0).gt(0)]
    design = np.column_stack(
        [np.ones(len(values), dtype=float), values.to_numpy(float)]
    )
    response = frame["FISUS40"].to_numpy(float)
    coefficients = np.linalg.lstsq(design, response, rcond=None)[0]
    return pd.Series(response - design @ coefficients, index=frame.index)


def delta_joint(values: pd.Series, states: pd.Series) -> float:
    means = values.groupby(states).mean()
    if not {"G+C+", "G+C-", "G-C+"}.issubset(means.index):
        return np.nan
    return float(
        0.5 * (means["G+C+"] - means["G+C-"])
        + 0.5 * (means["G+C+"] - means["G-C+"])
    )


def state_counts(states: pd.Series) -> dict[str, int]:
    counts = states.value_counts()
    return {state: int(counts.get(state, 0)) for state in ["G+C+", "G+C-", "G-C+", "G-C-"]}


def patch_scores_for_scale(
    section: str,
    cohort: str,
    donor: str,
    spots: pd.DataFrame,
    counts: pd.DataFrame,
    centers: np.ndarray,
    neighbors: np.ndarray,
    gene_sets: dict[str, list[str]],
    fisus: list[str],
    foxm1: list[str],
) -> pd.DataFrame:
    patch_counts = np.vstack(
        [counts.iloc[neighbor_set].sum(axis=0).to_numpy(float) for neighbor_set in neighbors]
    )
    totals = patch_counts.sum(axis=1)
    expression = np.log1p(patch_counts / np.maximum(totals, 1)[:, None] * 1e6)
    z = zscore_patches(pd.DataFrame(expression, columns=counts.columns))
    scores = module_scores(z, gene_sets, fisus, foxm1)
    scores["FISUS40_adj"] = adjusted_fisus(scores)
    centers_frame = spots.iloc[centers].reset_index(drop=True)
    scores["local_state"] = centers_frame["state"].to_numpy()
    scores["cohort"] = cohort
    scores["section"] = section
    scores["donor"] = donor
    scores["array_row"] = centers_frame["array_row"].to_numpy()
    scores["array_col"] = centers_frame["array_col"].to_numpy()
    scores["barcode"] = centers_frame["barcode"].to_numpy()
    scores["scale"] = len(neighbors[0])
    scores["n_spots"] = len(neighbors[0])
    scores["patch_total_counts"] = totals
    return scores


def block_permutation_delta(
    frame: pd.DataFrame,
    rng: np.random.Generator,
    permutations: int,
) -> np.ndarray:
    block = (
        (frame["array_row"].to_numpy(float) // 6).astype(int) * 1000
        + (frame["array_col"].to_numpy(float) // 6).astype(int)
    )
    states = frame["state"].to_numpy()
    values = frame["FISUS40"].to_numpy(float)
    null = []
    for _ in range(permutations):
        shuffled = states.copy()
        for block_id in np.unique(block):
            indices = np.where(block == block_id)[0]
            shuffled[indices] = rng.permutation(states[indices])
        null.append(delta_joint(pd.Series(values), pd.Series(shuffled)))
    return np.asarray(null, float)


def bootstrap_mean(values: np.ndarray, draws: int, rng: np.random.Generator) -> tuple[float, float, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    sample = rng.choice(values, size=(draws, len(values)), replace=True)
    means = sample.mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def signflip_p(values: np.ndarray, rng: np.random.Generator, draws: int) -> float:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan
    observed = float(values.mean())
    signs = rng.choice([-1.0, 1.0], size=(draws, len(values)))
    null = (signs * values).mean(axis=1)
    return float((np.sum(null >= observed) + 1) / (draws + 1))


def process_section(
    cohort: str,
    section: str,
    donor: str,
    spots: pd.DataFrame,
    npz_path: Path,
    gene_sets: dict[str, list[str]],
    fisus: list[str],
    foxm1: list[str],
    rng: np.random.Generator,
) -> tuple[list[pd.DataFrame], list[dict[str, object]], np.ndarray]:
    loaded = np.load(npz_path, allow_pickle=True)
    barcodes = loaded["barcodes"].astype(str)
    counts = pd.DataFrame(
        loaded["counts"],
        index=barcodes,
        columns=loaded["genes"].astype(str),
    )
    spots = spots.set_index("barcode").loc[
        spots.set_index("barcode").index.intersection(counts.index)
    ].reset_index()
    counts = counts.loc[spots["barcode"]]

    totals = pd.Series(loaded["totals"], index=barcodes).reindex(spots["barcode"])
    local_means = counts.div(totals, axis=0) * 1e6
    local_z = zscore_patches(np.log1p(local_means))
    local_scores = module_scores(local_z, gene_sets, fisus, foxm1)
    local_scores["state"] = derive_state(local_scores)
    spots = spots.merge(
        local_scores[["state"]].rename(columns={"state": "state_recalc"}),
        left_on="barcode",
        right_index=True,
        how="left",
    )

    min_state = min(
        int(
            spots.loc[spots["state"].eq(state)].shape[0]
        )
        for state in ["G+C+", "G+C-", "G-C+", "G-C-"]
    )
    center_n = min(N_CENTERS_PER_STATE, min_state)
    center_indices = []
    for state in ["G+C+", "G+C-", "G-C+", "G-C-"]:
        candidates = spots.index[spots["state"].eq(state)].to_numpy()
        center_indices.extend(
            rng.choice(candidates, size=center_n, replace=False).tolist()
        )
    centers = np.asarray(sorted(center_indices), dtype=int)
    coordinates = spots[["array_row", "array_col"]].to_numpy(float)
    tree = cKDTree(coordinates)

    patch_frames = []
    section_rows = []
    null_frames = {}
    for scale in SCALES:
        _, neighbor_indices = tree.query(coordinates[centers], k=scale)
        if scale == 1:
            neighbor_indices = neighbor_indices[:, None]
        patches = patch_scores_for_scale(
            section,
            cohort,
            donor,
            spots,
            counts,
            centers,
            neighbor_indices,
            gene_sets,
            fisus,
            foxm1,
        )
        patch_frames.append(patches)
        raw = delta_joint(patches["FISUS40"], patches["state"])
        adjusted = delta_joint(patches["FISUS40_adj"], patches["state"])
        fixed = delta_joint(patches["FISUS40"], patches["local_state"])
        reclassified = float(
            np.mean(patches["state"].to_numpy() != patches["local_state"].to_numpy())
        )
        row = {
            "cohort": cohort,
            "section": section,
            "donor": donor,
            "scale": scale,
            "n_centers_per_state": center_n,
            "n_patch_spots": scale,
            "delta_joint": raw,
            "delta_joint_composition_adjusted": adjusted,
            "delta_joint_fixed_local_state": fixed,
            "reclassified_fraction": reclassified,
            **{f"n_{state}": value for state, value in state_counts(patches["state"]).items()},
        }
        section_rows.append(row)
        null_frames[scale] = block_permutation_delta(patches, rng, NULL_PERMUTATIONS)

    # A common null index allows cohort-level summaries without changing the
    # within-section block-preserving permutations.
    null_rows = []
    for scale in SCALES:
        values = null_frames[scale]
        for permutation_index, value in enumerate(values):
            null_rows.append(
                {
                    "cohort": cohort,
                    "donor": donor,
                    "section": section,
                    "scale": scale,
                    "permutation": permutation_index,
                    "delta_joint": value,
                }
            )
    return patch_frames, section_rows, pd.DataFrame(null_rows)


def summarize(
    sections: pd.DataFrame,
    nulls: pd.DataFrame,
    donor_patches: pd.DataFrame,
) -> None:
    rng = np.random.default_rng(SEED + 1)
    donor = (
        sections.groupby(["cohort", "donor", "scale"], as_index=False)
        .agg(
            delta_joint=("delta_joint", "mean"),
            delta_joint_composition_adjusted=("delta_joint_composition_adjusted", "mean"),
            delta_joint_fixed_local_state=("delta_joint_fixed_local_state", "mean"),
            reclassified_fraction=("reclassified_fraction", "mean"),
            n_sections=("section", "nunique"),
        )
    )
    donor.to_csv(OUT / "coarsening_donor_effects.tsv", sep="\t", index=False)

    summary_rows = []
    for (cohort, scale), frame in donor.groupby(["cohort", "scale"]):
        raw = frame["delta_joint"].to_numpy(float)
        adjusted = frame["delta_joint_composition_adjusted"].to_numpy(float)
        fixed = frame["delta_joint_fixed_local_state"].to_numpy(float)
        raw_mean, raw_low, raw_high = bootstrap_mean(raw, BOOTSTRAP_DRAWS, rng)
        adj_mean, adj_low, adj_high = bootstrap_mean(
            adjusted, BOOTSTRAP_DRAWS, rng
        )
        fixed_mean, fixed_low, fixed_high = bootstrap_mean(
            fixed, BOOTSTRAP_DRAWS, rng
        )
        test = wilcoxon(raw, alternative="greater", method="auto")
        summary_rows.append(
            {
                "cohort": cohort,
                "scale": scale,
                "n_donors": len(frame),
                "delta_joint_mean": raw_mean,
                "delta_joint_ci_low": raw_low,
                "delta_joint_ci_high": raw_high,
                "delta_joint_positive_donors": int((raw > 0).sum()),
                "delta_joint_wilcoxon_p": float(test.pvalue),
                "composition_adjusted_mean": adj_mean,
                "composition_adjusted_ci_low": adj_low,
                "composition_adjusted_ci_high": adj_high,
                "composition_adjusted_positive_donors": int((adjusted > 0).sum()),
                "fixed_state_mean": fixed_mean,
                "fixed_state_ci_low": fixed_low,
                "fixed_state_ci_high": fixed_high,
                "reclassified_fraction_mean": float(
                    frame["reclassified_fraction"].mean()
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "coarsening_cohort_summary.tsv", sep="\t", index=False)

    scale_rows = []
    for cohort, cohort_frame in donor.groupby("cohort"):
        local = (
            cohort_frame.loc[cohort_frame["scale"].eq(1)]
            .set_index("donor")["delta_joint"]
        )
        local_adj = (
            cohort_frame.loc[cohort_frame["scale"].eq(1)]
            .set_index("donor")["delta_joint_composition_adjusted"]
        )
        for scale in [7, 19, 37]:
            coarse = (
                cohort_frame.loc[cohort_frame["scale"].eq(scale)]
                .set_index("donor")["delta_joint"]
            )
            coarse_adj = (
                cohort_frame.loc[cohort_frame["scale"].eq(scale)]
                .set_index("donor")["delta_joint_composition_adjusted"]
            )
            common = local.index.intersection(coarse.index)
            diff = (local.loc[common] - coarse.loc[common]).to_numpy(float)
            diff_adj = (
                local_adj.loc[common] - coarse_adj.loc[common]
            ).to_numpy(float)
            mean, low, high = bootstrap_mean(diff, BOOTSTRAP_DRAWS, rng)
            mean_adj, low_adj, high_adj = bootstrap_mean(
                diff_adj, BOOTSTRAP_DRAWS, rng
            )
            scale_rows.append(
                {
                    "cohort": cohort,
                    "comparison": f"local_minus_{scale}",
                    "n_donors": len(common),
                    "delta_scale_mean": mean,
                    "delta_scale_ci_low": low,
                    "delta_scale_ci_high": high,
                    "delta_scale_positive_donors": int((diff > 0).sum()),
                    "delta_scale_signflip_p": signflip_p(diff, rng, BOOTSTRAP_DRAWS),
                    "delta_scale_adjusted_mean": mean_adj,
                    "delta_scale_adjusted_ci_low": low_adj,
                    "delta_scale_adjusted_ci_high": high_adj,
                    "delta_scale_adjusted_positive_donors": int(
                        (diff_adj > 0).sum()
                    ),
                    "delta_scale_adjusted_signflip_p": signflip_p(
                        diff_adj, rng, BOOTSTRAP_DRAWS
                    ),
                }
            )
    scale_tests = pd.DataFrame(scale_rows)
    scale_tests.to_csv(OUT / "coarsening_scale_tests.tsv", sep="\t", index=False)

    donor_null = (
        nulls.groupby(["cohort", "donor", "scale", "permutation"], as_index=False)[
            "delta_joint"
        ]
        .mean()
    )
    cohort_null = (
        donor_null.groupby(["cohort", "scale", "permutation"], as_index=False)[
            "delta_joint"
        ]
        .mean()
    )
    cohort_null.to_csv(
        OUT / "coarsening_block_permutation_null.tsv",
        sep="\t",
        index=False,
    )
    null_p_rows = []
    for row in summary.itertuples():
        distribution = cohort_null.loc[
            cohort_null["cohort"].eq(row.cohort)
            & cohort_null["scale"].eq(row.scale),
            "delta_joint",
        ].to_numpy(float)
        p = float(
            (np.sum(distribution >= row.delta_joint_mean) + 1)
            / (len(distribution) + 1)
        )
        null_p_rows.append(
            {
                "cohort": row.cohort,
                "scale": row.scale,
                "observed_delta_joint": row.delta_joint_mean,
                "block_permutation_p": p,
            }
        )
    pd.DataFrame(null_p_rows).to_csv(
        OUT / "coarsening_block_permutation_tests.tsv",
        sep="\t",
        index=False,
    )

    donor_patches.groupby(["cohort", "scale"], as_index=False).agg(
        n_patches=("barcode", "size")
    ).to_csv(OUT / "coarsening_patch_counts.tsv", sep="\t", index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    spots_all = pd.read_csv(SPOTS, sep="\t")
    spots_all["state"] = derive_state(spots_all)
    gene_sets = ars.read_gmt()
    fisus = pd.read_csv(FISUS_PATH, sep="\t")["gene"].str.upper().tolist()
    foxm1 = pd.read_csv(FOXM1_SIGNATURE_FILE, sep="\t")
    foxm1 = foxm1.loc[
        foxm1["signature"].eq("FOXM1_activity_primary"), "gene"
    ].str.upper().tolist()

    all_patches = []
    all_sections = []
    all_nulls = []
    for (cohort, section, donor), spots in spots_all.groupby(
        ["cohort", "section", "donor"]
    ):
        npz_path = NPZ_ROOT / cohort / f"{section}.npz"
        if not npz_path.exists():
            print("missing", npz_path, flush=True)
            continue
        patches, section_rows, nulls = process_section(
            cohort,
            section,
            donor,
            spots,
            npz_path,
            gene_sets,
            fisus,
            foxm1,
            rng,
        )
        all_patches.extend(patches)
        all_sections.extend(section_rows)
        all_nulls.append(nulls)
        print("processed", cohort, section, flush=True)

    sections = pd.DataFrame(all_sections)
    nulls = pd.concat(all_nulls, ignore_index=True)
    patch_frame = pd.concat(all_patches, ignore_index=True)
    sections.to_csv(OUT / "coarsening_section_summary.tsv", sep="\t", index=False)
    patch_frame.to_csv(
        OUT / "coarsening_patch_scores.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    summarize(sections, nulls, patch_frame)
    metadata = {
        "seed": SEED,
        "scales_in_spots": list(SCALES),
        "centers_per_state_max": N_CENTERS_PER_STATE,
        "block_permutations": NULL_PERMUTATIONS,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "score_recalculation": (
            "Raw counts were summed within each nearest-neighbour patch, "
            "converted to log1p(CPM), gene-standardized within section and "
            "re-scored using the frozen FISUS40, Hallmark glycolysis and "
            "cell-cycle definitions."
        ),
    }
    (OUT / "coarsening_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("completed", OUT)


if __name__ == "__main__":
    main()
