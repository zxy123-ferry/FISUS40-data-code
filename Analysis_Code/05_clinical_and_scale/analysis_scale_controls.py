from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, wilcoxon


ROOT = Path(
    os.environ.get("FISUS40_WORKSPACE", Path.home() / "FISUS40_WORKSPACE")
)
OUT = ROOT / "work" / "fisus_v25" / "analysis"
OLD_ANALYSIS = ROOT / "revised_v22" / "analysis"
OLD_PATCHES = OLD_ANALYSIS / "coarsening_patch_scores.tsv.gz"
SPOTS_PATH = (
    ROOT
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
FOXM1_PATH = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\regulator_analysis_20261123"
    r"\signature_analysis\FOXM1_activity_signature_genes.tsv"
)

sys.path.insert(0, str(SOURCE_SCRIPTS))
import analysis_lib as ars  # noqa: E402


SCALES = (1, 7, 19, 37)
RANDOM_REPLICATES = 3
N_RANDOM_SIGNATURES = 20
BOOTSTRAP_DRAWS = 10000
SEED = 2026113001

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
STROMAL_INTERFACE = [
    "COL1A1",
    "COL3A1",
    "FN1",
    "INHBA",
    "POSTN",
    "FAP",
    "GREM1",
]
TUMOR_CORE = ["EPCAM", "KRT8", "KRT18", "MKI67", "TOP2A"]

MARKER_SETS = {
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
}

OUYANG7 = ["EIF4E", "EXOSC1", "IARS1", "IGFBP1", "SPCS1", "TSPYL2", "TUBB2A"]
NOX5_14 = [
    "NOX5",
    "UMOD",
    "GABARAPL2",
    "CYP19A1",
    "VWF",
    "BFAR",
    "NOX4",
    "PROC",
    "F5",
    "BMP4",
    "PEX5",
    "SEC16A",
    "DNAJB2",
    "CFP",
]


def score_module(z: pd.DataFrame, genes: list[str]) -> pd.Series:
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


def residualize(frame: pd.DataFrame, target: str) -> pd.Series:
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
    response = frame[target].to_numpy(float)
    coefficients = np.linalg.lstsq(design, response, rcond=None)[0]
    return pd.Series(response - design @ coefficients, index=frame.index)


def patch_scores(
    counts: np.ndarray,
    genes: np.ndarray,
    indices: np.ndarray,
    signatures: dict[str, list[str]],
    hallmark_sets: dict[str, list[str]],
) -> pd.DataFrame:
    patch_counts = counts[indices].sum(axis=1)
    totals = patch_counts.sum(axis=1)
    expression = np.log1p(
        patch_counts / np.maximum(totals, 1)[:, None] * 1e6
    )
    z = zscore_patches(pd.DataFrame(expression, columns=genes))
    scores = pd.DataFrame(index=z.index)
    scores["G"] = score_module(z, signatures["Glycolysis"])
    scores["C"] = score_module(z, signatures["Cell cycle"])
    scores["K"] = np.minimum(scores["G"], scores["C"])
    scores["Glycolysis"] = scores["G"]
    scores["Cell cycle"] = scores["C"]
    for name, geneset in signatures.items():
        if name not in {"Glycolysis", "Cell cycle"}:
            scores[name] = score_module(z, geneset)
    for name, geneset in MARKER_SETS.items():
        scores[name] = score_module(z, geneset)
    for name, geneset in hallmark_sets.items():
        scores[name] = score_module(z, geneset)
    scores["FISUS40_adj"] = residualize(scores, "FISUS40")
    scores["K_adj"] = residualize(scores, "K")
    scores["state"] = derive_state(scores)
    scores["patch_total_counts"] = totals
    return scores


def delta_joint(values: pd.Series, states: pd.Series) -> float:
    means = values.groupby(states).mean()
    if not {"G+C+", "G+C-", "G-C+"}.issubset(means.index):
        return float("nan")
    return float(
        0.5 * (means["G+C+"] - means["G+C-"])
        + 0.5 * (means["G+C+"] - means["G-C+"])
    )


def bootstrap_mean(
    values: np.ndarray, draws: int, rng: np.random.Generator
) -> tuple[float, float, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return math.nan, math.nan, math.nan
    sample = rng.choice(values, size=(draws, len(values)), replace=True)
    means = sample.mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def signflip_p(
    values: np.ndarray, draws: int, rng: np.random.Generator, alternative: str = "greater"
) -> float:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return math.nan
    observed = float(values.mean())
    signs = rng.choice((-1.0, 1.0), size=(draws, len(values)))
    null = (signs * values).mean(axis=1)
    if alternative == "less":
        return float((np.sum(null <= observed) + 1) / (draws + 1))
    return float((np.sum(null >= observed) + 1) / (draws + 1))


def count_bins(totals: pd.Series, n_bins: int = 10) -> np.ndarray:
    ranks = totals.rank(method="average", pct=True).to_numpy()
    return np.minimum((ranks * n_bins).astype(int), n_bins - 1)


def random_patch_indices(
    real_indices: np.ndarray,
    center: int,
    count_bin_values: np.ndarray,
    pools: dict[int, np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    desired = [int(count_bin_values[index]) for index in real_indices]
    selected: list[int] = []
    selected_set: set[int] = set()
    for strata in desired:
        candidates = pools.get(strata, np.array([], dtype=int))
        candidates = np.asarray(
            [index for index in candidates if index not in selected_set and index != center],
            dtype=int,
        )
        if len(candidates):
            chosen = int(rng.choice(candidates))
            selected.append(chosen)
            selected_set.add(chosen)
    if len(selected) < len(desired):
        all_indices = rng.permutation(len(count_bin_values))
        for index in all_indices:
            if len(selected) >= len(desired):
                break
            index = int(index)
            if index == center or index in selected_set:
                continue
            selected.append(index)
            selected_set.add(index)
    return np.asarray(selected[: len(desired)], dtype=int)


def make_random_signatures(
    mean_log_expression: pd.Series,
    all_pool: list[str],
    fisus_protein: list[str],
    fisus_upr: list[str],
    rng: np.random.Generator,
) -> dict[str, list[str]]:
    sets: dict[str, list[str]] = {}
    target_genes = fisus_protein + fisus_upr
    for set_index in range(1, N_RANDOM_SIGNATURES + 1):
        chosen: list[str] = []
        for target_gene in target_genes:
            available = [
                gene for gene in all_pool if gene not in chosen
            ]
            if target_gene in mean_log_expression.index:
                target_value = float(mean_log_expression.loc[target_gene])
                ranked = sorted(
                    available,
                    key=lambda gene: abs(
                        float(mean_log_expression.loc[gene]) - target_value
                    ),
                )
                candidates = ranked[:12]
            else:
                candidates = available
            if not candidates:
                break
            chosen.append(str(rng.choice(candidates)))
        if len(chosen) == len(target_genes):
            sets[f"Random40_{set_index:02d}"] = chosen
    return sets


def build_signatures(
    fisus_frame: pd.DataFrame, foxm1: list[str]
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, list[str]]]:
    fisus_protein = (
        fisus_frame.loc[fisus_frame["program"].eq("Protein Secretion"), "gene"]
        .str.upper()
        .tolist()
    )
    fisus_upr = (
        fisus_frame.loc[fisus_frame["program"].eq("UPR"), "gene"]
        .str.upper()
        .tolist()
    )
    hallmark = ars.read_gmt()
    signatures = {
        "Glycolysis": hallmark["Glycolysis"],
        "Cell cycle": hallmark["CELL_CYCLE"],
        "FISUS40": fisus_protein + fisus_upr,
        "Protein Secretion": hallmark["Protein Secretion"],
        "UPR": hallmark["Unfolded Protein Response"],
        "Ouyang7": OUYANG7,
        "NOX5-14": NOX5_14,
        "FOXM1_signature": foxm1,
    }
    return signatures, hallmark, {"protein": fisus_protein, "upr": fisus_upr}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    spots_all = pd.read_csv(SPOTS_PATH, sep="\t")
    spots_all["state"] = derive_state(spots_all)
    old_patches = pd.read_csv(OLD_PATCHES, sep="\t")
    centers_by_section = {
        (cohort, section): frame.sort_values("barcode")["barcode"].tolist()
        for (cohort, section), frame in old_patches.loc[
            old_patches["scale"].eq(1)
        ].groupby(["cohort", "section"])
    }

    fisus_frame = pd.read_csv(FISUS_PATH, sep="\t")
    foxm1_frame = pd.read_csv(FOXM1_PATH, sep="\t")
    foxm1 = (
        foxm1_frame.loc[
            foxm1_frame["signature"].eq("FOXM1_activity_primary"), "gene"
        ]
        .str.upper()
        .tolist()
    )
    signatures, hallmark_all, fisus_parts = build_signatures(fisus_frame, foxm1)

    # Select 45 Hallmark sets with the broadest representation in the shared
    # spatial gene panel. This avoids ranking pathways represented by only a
    # handful of genes.
    first_npz = next(NPZ_ROOT.glob("*/*.npz"))
    first_loaded = np.load(first_npz, allow_pickle=True)
    panel_genes = {str(gene).upper() for gene in first_loaded["genes"]}
    coverage_rows = []
    for name, genes in hallmark_all.items():
        if name in {"G1_S", "G2_M", "CELL_CYCLE"}:
            continue
        coverage_rows.append(
            {
                "hallmark": name,
                "genes_total": len(genes),
                "genes_in_panel": sum(gene in panel_genes for gene in genes),
            }
        )
    coverage = pd.DataFrame(coverage_rows)
    coverage = coverage.loc[coverage["genes_in_panel"].ge(5)]
    coverage = coverage.sort_values(
        ["genes_in_panel", "hallmark"], ascending=[False, True]
    ).head(45)
    hallmark_sets = {
        row.hallmark: hallmark_all[row.hallmark]
        for row in coverage.itertuples()
    }
    coverage.to_csv(OUT / "hallmark_panel_coverage.tsv", sep="\t", index=False)

    # Estimate a common expression axis for expression-matched random sets.
    expression_sum = pd.Series(dtype=float)
    observed_cells = 0
    for npz_path in sorted(NPZ_ROOT.glob("*/*.npz")):
        loaded = np.load(npz_path, allow_pickle=True)
        counts = loaded["counts"].astype(float)
        totals = loaded["totals"].astype(float)
        genes = loaded["genes"].astype(str)
        cpm = counts / np.maximum(totals, 1)[:, None] * 1e6
        current = pd.Series(cpm.sum(axis=0), index=genes)
        expression_sum = expression_sum.add(current, fill_value=0)
        observed_cells += len(loaded["barcodes"])
    mean_log_expression = np.log1p(expression_sum / max(observed_cells, 1))
    mean_log_expression.index = mean_log_expression.index.str.upper()
    mean_log_expression = mean_log_expression.groupby(level=0).mean()

    fisus_set = set(fisus_parts["protein"] + fisus_parts["upr"])
    all_pool = [
        gene
        for gene in mean_log_expression.index
        if gene not in fisus_set
    ]
    random_signatures = make_random_signatures(
        mean_log_expression,
        all_pool,
        fisus_parts["protein"],
        fisus_parts["upr"],
        rng,
    )
    signatures.update(random_signatures)

    section_metric_rows: list[dict[str, object]] = []
    hallmark_section_rows: list[dict[str, object]] = []
    metric_signatures = list(signatures) + ["FISUS40_composition_adjusted"]

    grouped = list(spots_all.groupby(["cohort", "section", "donor"], sort=True))
    section_limit = int(os.environ.get("FISUS_LIMIT_SECTIONS", "0"))
    for group_index, ((cohort, section, donor), spots) in enumerate(grouped, start=1):
        if section_limit and group_index > section_limit:
            break
        npz_path = NPZ_ROOT / cohort / f"{section}.npz"
        if not npz_path.exists():
            print("missing", npz_path, flush=True)
            continue
        loaded = np.load(npz_path, allow_pickle=True)
        barcodes = loaded["barcodes"].astype(str)
        genes = pd.Index([str(gene).upper() for gene in loaded["genes"]])
        counts_df = pd.DataFrame(
            loaded["counts"], index=barcodes, columns=genes
        )
        spots = spots.set_index("barcode")
        common = spots.index.intersection(counts_df.index)
        spots = spots.loc[common].reset_index()
        counts_df = counts_df.loc[spots["barcode"]]
        counts = counts_df.to_numpy(float)
        pixel_totals = (
            loaded["totals"].astype(float)
            if "totals" in loaded.files
            else counts.sum(axis=1)
        )
        totals_series = pd.Series(pixel_totals, index=barcodes).loc[
            spots["barcode"]
        ]
        bin_values = count_bins(totals_series)
        pools = {
            strata_id: np.where(bin_values == strata_id)[0]
            for strata_id in np.unique(bin_values)
        }
        coordinates = spots[["array_row", "array_col"]].to_numpy(float)
        center_barcodes = centers_by_section.get((cohort, section), [])
        center_indices = (
            spots.reset_index()
            .set_index("barcode")
            .loc[[barcode for barcode in center_barcodes if barcode in set(spots["barcode"])]]
            .reset_index()["index"]
            .to_numpy(int)
        )
        if len(center_indices) == 0:
            print("no centers", cohort, section, flush=True)
            continue
        tree = cKDTree(coordinates)

        continuous_by_scale: dict[int, pd.DataFrame] = {}
        for scale in SCALES:
            _, neighbors = tree.query(coordinates[center_indices], k=scale)
            if scale == 1:
                neighbors = neighbors[:, None]
            scores = patch_scores(
                counts, genes.to_numpy(), neighbors, signatures, hallmark_sets
            )
            scores["local_state"] = spots.iloc[center_indices]["state"].to_numpy()
            continuous_by_scale[scale] = scores
            for signature_name in metric_signatures:
                score_column = (
                    "FISUS40_adj"
                    if signature_name == "FISUS40_composition_adjusted"
                    else signature_name
                )
                section_metric_rows.append(
                    {
                        "cohort": cohort,
                        "section": section,
                        "donor": donor,
                        "scale": scale,
                        "signature": signature_name,
                        "mode": "contiguous",
                        "delta_joint": delta_joint(
                            scores[score_column], scores["state"]
                        ),
                        "n_patches": len(scores),
                    }
                )
            for hallmark_name in hallmark_sets:
                valid = scores[[hallmark_name, "K_adj"]].dropna()
                rho = (
                    float(spearmanr(valid[hallmark_name], valid["K_adj"]).statistic)
                    if len(valid) >= 10
                    else math.nan
                )
                hallmark_section_rows.append(
                    {
                        "cohort": cohort,
                        "section": section,
                        "donor": donor,
                        "scale": scale,
                        "hallmark": hallmark_name,
                        "residual_k_rho": rho,
                        "genes_in_panel": int(
                            coverage.loc[
                                coverage["hallmark"].eq(hallmark_name),
                                "genes_in_panel",
                            ].iloc[0]
                        ),
                    }
                )

            if scale == 1:
                continue
            replicate_deltas: dict[str, list[float]] = {
                signature_name: [] for signature_name in metric_signatures
            }
            for _ in range(RANDOM_REPLICATES):
                random_neighbors = np.vstack(
                    [
                        random_patch_indices(
                            real_indices=neighbors[center_position],
                            center=int(center_indices[center_position]),
                            count_bin_values=bin_values,
                            pools=pools,
                            rng=rng,
                        )
                        for center_position in range(len(center_indices))
                    ]
                )
                random_scores = patch_scores(
                    counts,
                    genes.to_numpy(),
                    random_neighbors,
                    signatures,
                    hallmark_sets,
                )
                for signature_name in metric_signatures:
                    score_column = (
                        "FISUS40_adj"
                        if signature_name == "FISUS40_composition_adjusted"
                        else signature_name
                    )
                    replicate_deltas[signature_name].append(
                        delta_joint(
                            random_scores[score_column],
                            random_scores["state"],
                        )
                    )
            for signature_name, deltas in replicate_deltas.items():
                section_metric_rows.append(
                    {
                        "cohort": cohort,
                        "section": section,
                        "donor": donor,
                        "scale": scale,
                        "signature": signature_name,
                        "mode": "random_matched",
                        "delta_joint": float(np.nanmean(deltas)),
                        "n_patches": len(center_indices) * RANDOM_REPLICATES,
                    }
                )
        print(
            f"processed {group_index}/{len(grouped)} {cohort} {section}",
            flush=True,
        )

    metrics = pd.DataFrame(section_metric_rows)
    metrics.to_csv(OUT / "scale_section_metrics.tsv", sep="\t", index=False)
    hallmark_sections = pd.DataFrame(hallmark_section_rows)
    hallmark_sections.to_csv(
        OUT / "hallmark_residual_k_sections.tsv", sep="\t", index=False
    )

    donor = (
        metrics.groupby(
            ["cohort", "donor", "scale", "signature", "mode"],
            as_index=False,
        )
        .agg(delta_joint=("delta_joint", "mean"))
    )
    donor.to_csv(OUT / "scale_donor_metrics.tsv", sep="\t", index=False)

    # Scale slopes across 1, 7, 19 and 37 spots for each donor/signature.
    slope_rows = []
    for (cohort, donor_id, signature_name), frame in donor.loc[
        donor["mode"].eq("contiguous")
    ].groupby(["cohort", "donor", "signature"]):
        frame = frame.sort_values("scale").dropna(subset=["delta_joint"])
        if len(frame) < 3:
            continue
        slope = float(
            np.polyfit(np.log(frame["scale"].to_numpy(float)), frame["delta_joint"], 1)[0]
        )
        slope_rows.append(
            {
                "cohort": cohort,
                "donor": donor_id,
                "signature": signature_name,
                "scale_slope_per_log_spot": slope,
            }
        )
    slopes = pd.DataFrame(slope_rows)
    slopes.to_csv(OUT / "scale_donor_slopes.tsv", sep="\t", index=False)

    metrics_rng = np.random.default_rng(SEED + 10)
    summary_rows = []
    for (cohort, scale, signature_name), frame in metrics.loc[
        metrics["mode"].eq("contiguous")
    ].groupby(["cohort", "scale", "signature"]):
        values = (
            frame.groupby("donor")["delta_joint"].mean().to_numpy(float)
        )
        mean, low, high = bootstrap_mean(values, BOOTSTRAP_DRAWS, metrics_rng)
        summary_rows.append(
            {
                "cohort": cohort,
                "scale": scale,
                "signature": signature_name,
                "mode": "contiguous",
                "n_donors": len(values),
                "mean": mean,
                "ci_low": low,
                "ci_high": high,
                "positive_donors": int(np.nansum(values > 0)),
            }
        )
    for (cohort, scale, signature_name), frame in metrics.loc[
        metrics["mode"].eq("random_matched")
    ].groupby(["cohort", "scale", "signature"]):
        values = (
            frame.groupby("donor")["delta_joint"].mean().to_numpy(float)
        )
        mean, low, high = bootstrap_mean(values, BOOTSTRAP_DRAWS, metrics_rng)
        summary_rows.append(
            {
                "cohort": cohort,
                "scale": scale,
                "signature": signature_name,
                "mode": "random_matched",
                "n_donors": len(values),
                "mean": mean,
                "ci_low": low,
                "ci_high": high,
                "positive_donors": int(np.nansum(values > 0)),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "scale_control_summary.tsv", sep="\t", index=False)

    # Paired contiguous-minus-random contrasts and local-minus-37 contrasts.
    contrast_rows = []
    for (cohort, scale, signature_name), frame in donor.groupby(
        ["cohort", "scale", "signature"]
    ):
        pivot = frame.pivot_table(
            index="donor",
            columns="mode",
            values="delta_joint",
            aggfunc="mean",
        )
        if {"contiguous", "random_matched"}.issubset(pivot.columns):
            values = (
                pivot["contiguous"] - pivot["random_matched"]
            ).dropna().to_numpy(float)
            mean, low, high = bootstrap_mean(values, BOOTSTRAP_DRAWS, metrics_rng)
            try:
                p_value = float(
                    wilcoxon(values, alternative="two-sided", method="auto").pvalue
                )
            except ValueError:
                p_value = math.nan
            contrast_rows.append(
                {
                    "cohort": cohort,
                    "comparison": f"contiguous_minus_random_{scale}",
                    "scale": scale,
                    "signature": signature_name,
                    "n_donors": len(values),
                    "effect": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "positive_donors": int((values > 0).sum()),
                    "p_value": p_value,
                }
            )
    for (cohort, signature_name), frame in donor.loc[
        donor["mode"].eq("contiguous")
    ].groupby(["cohort", "signature"]):
        pivot = frame.pivot_table(
            index="donor", columns="scale", values="delta_joint", aggfunc="mean"
        )
        if 1 in pivot.columns and 37 in pivot.columns:
            values = (pivot[1] - pivot[37]).dropna().to_numpy(float)
            mean, low, high = bootstrap_mean(values, BOOTSTRAP_DRAWS, metrics_rng)
            try:
                p_value = float(
                    wilcoxon(values, alternative="greater", method="auto").pvalue
                )
            except ValueError:
                p_value = math.nan
            contrast_rows.append(
                {
                    "cohort": cohort,
                    "comparison": "local_minus_37",
                    "scale": 37,
                    "signature": signature_name,
                    "n_donors": len(values),
                    "effect": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "positive_donors": int((values > 0).sum()),
                    "p_value": p_value,
                }
            )
    contrasts = pd.DataFrame(contrast_rows)
    contrasts.to_csv(OUT / "scale_contrasts.tsv", sep="\t", index=False)

    slope_summary_rows = []
    for (cohort, signature_name), frame in slopes.groupby(["cohort", "signature"]):
        values = frame["scale_slope_per_log_spot"].to_numpy(float)
        mean, low, high = bootstrap_mean(values, BOOTSTRAP_DRAWS, metrics_rng)
        slope_summary_rows.append(
            {
                "cohort": cohort,
                "signature": signature_name,
                "n_donors": len(values),
                "mean_slope": mean,
                "ci_low": low,
                "ci_high": high,
            }
        )
    pd.DataFrame(slope_summary_rows).to_csv(
        OUT / "scale_slope_summary.tsv", sep="\t", index=False
    )

    # Rank all measured Hallmark programmes at each scale and quantify how the
    # ordering changes when tissue is coarsened.
    hallmark_scales = (
        hallmark_sections.groupby(["scale", "hallmark"], as_index=False)
        .agg(mean_rho=("residual_k_rho", "mean"))
    )
    hallmark_scales["rank"] = hallmark_scales.groupby("scale")["mean_rho"].rank(
        ascending=False, method="min"
    )
    hallmark_scales.to_csv(
        OUT / "hallmark_scale_ranking.tsv", sep="\t", index=False
    )
    rank_rows = []
    for reference in SCALES:
        left = hallmark_scales.loc[
            hallmark_scales["scale"].eq(reference),
            ["hallmark", "mean_rho", "rank"],
        ].set_index("hallmark")
        for comparison in SCALES:
            right = hallmark_scales.loc[
                hallmark_scales["scale"].eq(comparison),
                ["hallmark", "mean_rho", "rank"],
            ].set_index("hallmark")
            common = left.index.intersection(right.index)
            rank_rows.append(
                {
                    "reference_scale": reference,
                    "comparison_scale": comparison,
                    "n_programmes": len(common),
                    "spearman_rho": float(
                        spearmanr(
                            left.loc[common, "mean_rho"],
                            right.loc[common, "mean_rho"],
                        ).statistic
                    ),
                    "top5_overlap": len(
                        set(left.loc[common, "rank"].nsmallest(5).index)
                        & set(right.loc[common, "rank"].nsmallest(5).index)
                    ),
                    "top10_overlap": len(
                        set(left.loc[common, "rank"].nsmallest(10).index)
                        & set(right.loc[common, "rank"].nsmallest(10).index)
                    ),
                    "sign_changes": int(
                        np.sign(left.loc[common, "mean_rho"]).ne(
                            np.sign(right.loc[common, "mean_rho"])
                        ).sum()
                    ),
                }
            )
    pd.DataFrame(rank_rows).to_csv(
        OUT / "hallmark_rank_stability.tsv", sep="\t", index=False
    )

    metadata = {
        "seed": SEED,
        "scales_in_spots": list(SCALES),
        "random_patch_replicates": RANDOM_REPLICATES,
        "random_signature_draws": N_RANDOM_SIGNATURES,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "random_patch_matching": (
            "Random non-center spot sets were sampled within each section to "
            "match the observed patch size and total-count decile composition. "
            "Cell-state composition was addressed in a separate adjusted "
            "sensitivity analysis."
        ),
        "hallmark_note": (
            "Forty-five measurable Hallmark programmes with at least five "
            "genes represented in the shared spatial panel were ranked at each "
            "coarsening scale."
        ),
    }
    (OUT / "scale_control_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("analysis complete", OUT)


if __name__ == "__main__":
    main()
