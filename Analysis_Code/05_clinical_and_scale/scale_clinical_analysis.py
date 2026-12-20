from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests


ROOT = Path(
    os.environ.get("FISUS40_WORKSPACE", Path.home() / "FISUS40_WORKSPACE")
)
WORK = ROOT / "work" / "fisus_v27_clinical_scale"
OUT = WORK / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

SPOTS_PATH = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\FISUS40_V19_Review_Corrections_20261126"
    r"\analysis\general\spatial_v17_spots.tsv.gz"
)
NPZ_ROOT = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\revision_v17_novelty_20261125"
    r"\data\spatial_npz\GSE270678"
)
FISUS_PATH = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\advanced_drylab_20261125"
    r"\analysis\FISUS40_frozen_genes.tsv"
)
FOXM1_PATH = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\regulator_analysis_20261123"
    r"\signature_analysis\FOXM1_activity_signature_genes.tsv"
)
SPATIAL_METADATA_PATH = OUT / "GSE270678_sample_metadata.tsv"
BULK_COUNTS_ROOT = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\1115paper1"
    r"\data\external\dataset_expansion_round5_20261119"
    r"\raw\GSE270679\extracted"
)
BULK_METADATA_PATH = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\1115paper1"
    r"\analysis\round5_20261119\bulk\round5_bulk_sample_scores.tsv"
)

SEED = 2026120101
SCALES = (1, 7, 19, 37)
PERMUTATIONS = 20000
BOOTSTRAP = 2000

MARKER_SETS = {
    "Epi": ["EPCAM", "KRT7", "KRT8", "KRT18", "KRT19"],
    "plasma": [
        "MZB1",
        "JCHAIN",
        "DERL3",
        "SDC1",
        "TNFRSF17",
        "IGHG1",
        "IGKC",
        "XBP1",
    ],
    "chief": ["PGC", "GIF", "MUC6", "ATP4A", "ATP4B", "CHIA"],
    "B_cell": ["MS4A1", "CD79A", "CD79B", "BANK1", "PAX5"],
    "T_cell": ["CD3D", "CD3E", "CD2", "TRAC", "IL7R"],
    "myeloid": ["LYZ", "CD68", "CD14", "C1QA", "C1QB", "AIF1"],
    "CAF": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FN1", "ACTA2", "PDGFRB"],
    "endothelial": ["PECAM1", "VWF", "KDR", "EMCN"],
    "DC": ["CD1C", "CLEC9A", "LAMP3", "CCR7", "CD83", "ID2"],
    "macrophage": ["SPP1", "APOE", "C1QA", "C1QB", "CD68", "LYZ"],
    "stromal_interface": ["COL1A1", "COL3A1", "FN1", "INHBA", "POSTN", "FAP", "GREM1"],
}

IMMUNE_SETS = ("B_cell", "T_cell", "myeloid", "DC", "macrophage")
STROMAL_SETS = ("CAF", "endothelial", "stromal_interface")
SCALE_ORDER = [
    "spot_1",
    "patch_7",
    "patch_19",
    "patch_37",
    "donor_spatial_pseudobulk",
    "donor_bulk",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_number(value: object) -> float:
    text = str(value).upper()
    if "III" in text:
        return 3.0
    if "II" in text:
        return 2.0
    if "I" in text:
        return 1.0
    return math.nan


def clean_gene(value: object) -> str | None:
    text = str(value).strip()
    if not text or text in {"---", "NA", "nan", "None"}:
        return None
    symbol = text
    if text.startswith("ENSG") and "_" in text:
        symbol = text.split("_", 1)[1]
    symbol = re.split(r"\s*///\s*|\s*//\s*", symbol)[0].strip().upper()
    return symbol if re.fullmatch(r"[A-Z0-9_.-]+", symbol) else None


def module_score(
    z: pd.DataFrame,
    genes: list[str],
    min_present: int = 2,
) -> pd.Series:
    present = [gene for gene in genes if gene in z.columns]
    if len(present) < min_present:
        return pd.Series(np.nan, index=z.index)
    return z[present].mean(axis=1)


def score_expression(
    expression: pd.DataFrame,
    fisus_genes: list[str],
    foxm1_genes: list[str],
) -> pd.DataFrame:
    expression = expression.copy()
    expression.columns = expression.columns.str.upper()
    expression = expression.T.groupby(level=0).mean().T
    z = expression.sub(expression.mean(axis=0), axis=1)
    z = z.div(z.std(axis=0, ddof=1).replace(0, np.nan), axis=1).fillna(0)
    missing_fisus = [gene for gene in fisus_genes if gene not in z.columns]
    if missing_fisus:
        raise ValueError(f"Missing FISUS40 genes: {missing_fisus}")
    scores = pd.DataFrame(index=z.index)
    scores["FISUS40"] = z[fisus_genes].mean(axis=1)
    scores["FOXM1_signature"] = module_score(z, foxm1_genes)
    for name, genes in MARKER_SETS.items():
        scores[name] = module_score(z, genes)
    scores["immune"] = scores[list(IMMUNE_SETS)].mean(axis=1)
    scores["stromal"] = scores[list(STROMAL_SETS)].mean(axis=1)
    return scores


def aggregate_patch_counts(
    selected_counts: np.ndarray,
    neighbors: np.ndarray,
    block_size: int = 1000,
) -> np.ndarray:
    result = np.empty((len(neighbors), selected_counts.shape[1]), dtype=float)
    for start in range(0, len(neighbors), block_size):
        stop = min(start + block_size, len(neighbors))
        result[start:stop] = selected_counts[neighbors[start:stop]].sum(axis=1)
    return result


def load_gene_inputs() -> tuple[list[str], list[str], list[str]]:
    fisus = pd.read_csv(FISUS_PATH, sep="\t")
    fisus_genes = fisus["gene"].astype(str).str.upper().tolist()
    if len(fisus_genes) != 40:
        raise ValueError(f"Expected 40 FISUS genes, got {len(fisus_genes)}")
    foxm1 = pd.read_csv(FOXM1_PATH, sep="\t")
    foxm1_genes = (
        foxm1.loc[
            foxm1["signature"].eq("FOXM1_activity_primary"), "gene"
        ]
        .astype(str)
        .str.upper()
        .tolist()
    )
    selected = list(
        dict.fromkeys(
            fisus_genes
            + foxm1_genes
            + [gene for genes in MARKER_SETS.values() for gene in genes]
        )
    )
    return fisus_genes, foxm1_genes, selected


def spatial_metadata() -> pd.DataFrame:
    metadata = pd.read_csv(SPATIAL_METADATA_PATH, sep="\t", dtype=str)
    metadata["donor"] = metadata["donor"].str.replace("Donor ", "D", regex=False)
    metadata["lauren"] = metadata["subtype"].str.strip()
    metadata["stage_num"] = metadata["stage"].map(stage_number)
    donor_metadata = (
        metadata.groupby("donor", as_index=False)
        .agg(stage=("stage", "first"), lauren=("lauren", "first"))
    )
    donor_metadata["stage_num"] = donor_metadata["stage"].map(stage_number)
    return donor_metadata


def calculate_spatial_scores(
    spots_all: pd.DataFrame,
    donor_metadata: pd.DataFrame,
    fisus_genes: list[str],
    foxm1_genes: list[str],
    selected_genes: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    spots = spots_all.loc[spots_all["cohort"].eq("GSE270678")].copy()
    section_groups = list(spots.groupby(["section", "donor"], sort=True))
    donor_counts: dict[str, np.ndarray | None] = {}
    donor_section_counts: dict[str, int] = {}
    donor_library_totals: dict[str, float] = {}
    donor_gene_order: list[str] | None = None
    observation_tables: dict[int, list[pd.DataFrame]] = {
        scale: [] for scale in SCALES
    }

    for group_index, ((section, donor), section_spots) in enumerate(
        section_groups, start=1
    ):
        npz_path = NPZ_ROOT / f"{section}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(npz_path)
        loaded = np.load(npz_path, allow_pickle=True)
        barcodes = loaded["barcodes"].astype(str)
        genes = pd.Index([str(gene).upper() for gene in loaded["genes"]])
        counts = pd.DataFrame(
            loaded["counts"].astype(float), index=barcodes, columns=genes
        )
        aligned = section_spots.set_index("barcode")
        common = aligned.index.intersection(counts.index)
        if len(common) < 10:
            raise ValueError(f"Too few aligned spots in {section}")
        aligned = aligned.loc[common]
        counts = counts.loc[common]
        current_present = [gene for gene in selected_genes if gene in counts.columns]
        if donor_gene_order is None:
            donor_gene_order = current_present
        missing_selected = [
            gene for gene in donor_gene_order if gene not in counts.columns
        ]
        if missing_selected:
            raise ValueError(
                f"Selected gene panel differs in {section}: {missing_selected}"
            )
        selected_present = donor_gene_order
        missing_fisus = [gene for gene in fisus_genes if gene not in selected_present]
        if missing_fisus:
            raise ValueError(f"Missing FISUS genes in {section}: {missing_fisus}")
        selected_counts = counts.loc[:, selected_present].to_numpy(float)
        # Use the loaded total counts where available so the denominator includes
        # every gene in the spatial panel, not only selected signature genes.
        all_counts = counts.to_numpy(float)
        library_sizes = all_counts.sum(axis=1)

        donor_counts.setdefault(donor, np.zeros(len(selected_present), dtype=float))
        donor_counts[donor] += selected_counts.sum(axis=0)
        donor_section_counts[donor] = donor_section_counts.get(donor, 0) + 1
        donor_library_totals[donor] = (
            donor_library_totals.get(donor, 0.0) + float(library_sizes.sum())
        )

        coordinates = aligned[["array_row", "array_col"]].to_numpy(float)
        tree = cKDTree(coordinates)
        for scale in SCALES:
            k = min(scale, len(coordinates))
            _, neighbors = tree.query(coordinates, k=k)
            if k == 1:
                neighbors = neighbors[:, None]
            patch_counts = aggregate_patch_counts(
                selected_counts, neighbors
            )
            patch_totals = library_sizes[neighbors].sum(axis=1)
            cpm = patch_counts / np.maximum(patch_totals, 1)[:, None] * 1e6
            expression = pd.DataFrame(
                np.log1p(cpm), columns=selected_present, index=common
            )
            expression["donor"] = donor
            expression["section"] = section
            observation_tables[scale].append(expression)
        print(
            f"processed spatial section {group_index}/{len(section_groups)} "
            f"{section}",
            flush=True,
        )

    donor_mean_rows: list[pd.DataFrame] = []
    observation_summary: list[dict[str, object]] = []
    for scale in SCALES:
        expression = pd.concat(observation_tables[scale], axis=0)
        donor_column = expression.pop("donor")
        section_column = expression.pop("section")
        scores = score_expression(expression, fisus_genes, foxm1_genes)
        scores["donor"] = donor_column.to_numpy()
        scores["section"] = section_column.to_numpy()
        scale_name = f"spot_{scale}" if scale == 1 else f"patch_{scale}"
        donor_scores = (
            scores.groupby("donor", as_index=False)
            .agg(
                FISUS40=("FISUS40", "mean"),
                FOXM1_signature=("FOXM1_signature", "mean"),
                Epi=("Epi", "mean"),
                plasma=("plasma", "mean"),
                chief=("chief", "mean"),
                immune=("immune", "mean"),
                stromal=("stromal", "mean"),
            )
        )
        donor_scores["scale"] = scale_name
        donor_mean_rows.append(donor_scores)
        observation_summary.append(
            {
                "scale": scale_name,
                "n_observations": len(scores),
                "n_donors": donor_scores["donor"].nunique(),
            }
        )

    # Donor pseudobulk uses all captured spots in all sections of a donor.
    pseudobulk_rows = []
    if donor_gene_order is None:
        raise ValueError("No spatial sections were processed")
    for donor, values in donor_counts.items():
        if values is None:
            continue
        total = donor_library_totals[donor]
        cpm = values / max(total, 1) * 1e6
        pseudobulk_rows.append(
            pd.Series(
                np.log1p(cpm),
                index=donor_gene_order,
                name=donor,
            )
        )
    donor_expression = pd.DataFrame(pseudobulk_rows)
    pseudobulk_scores = score_expression(
        donor_expression, fisus_genes, foxm1_genes
    )
    pseudobulk_scores = pseudobulk_scores.reset_index().rename(
        columns={"index": "donor"}
    )
    pseudobulk_scores["scale"] = "donor_spatial_pseudobulk"
    donor_mean_rows.append(pseudobulk_scores)

    donor_scores = pd.concat(donor_mean_rows, ignore_index=True)
    donor_scores = donor_scores.merge(donor_metadata, on="donor", how="left")
    donor_scores["stage_num"] = donor_scores["stage"].map(stage_number)
    metadata = {
        "spatial_observations": observation_summary,
        "donor_sections": donor_section_counts,
        "fisus_genes_checked": len(fisus_genes),
        "selected_spatial_genes": len(selected_genes),
    }
    return donor_scores, pd.DataFrame(observation_summary), metadata


def bulk_donor_scores(
    fisus_genes: list[str],
    foxm1_genes: list[str],
    selected_genes: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    metadata = pd.read_csv(BULK_METADATA_PATH, sep="\t")
    metadata = metadata.loc[
        metadata["cohort"].eq("GSE270679"),
        ["sample_id", "donor", "stage", "histology", "region_label"],
    ].copy()
    metadata["donor"] = metadata["donor"].str.replace(
        "Donor ", "D", regex=False
    )
    matrices = []
    selected_gene_set = set(selected_genes)
    for row in metadata.itertuples():
        path = BULK_COUNTS_ROOT / f"{row.sample_id}_{row.region_label}_counts.txt.gz"
        if not path.exists():
            candidates = list(BULK_COUNTS_ROOT.glob(f"{row.sample_id}_*_counts.txt.gz"))
            if len(candidates) != 1:
                raise FileNotFoundError(path)
            path = candidates[0]
        frame = pd.read_csv(path, sep="\t")
        frame["gene"] = frame["gene_id"].map(clean_gene)
        frame = frame.loc[frame["gene"].notna()]
        frame["count"] = pd.to_numeric(frame["expected_count"], errors="coerce").fillna(0)
        by_gene = frame.groupby("gene")["count"].sum()
        matrices.append(by_gene.rename(row.sample_id))
    all_counts = pd.concat(matrices, axis=1).fillna(0)

    donor_counts = {}
    sample_to_donor = metadata.set_index("sample_id")["donor"].to_dict()
    for sample in all_counts.columns:
        donor = sample_to_donor[sample]
        donor_counts[donor] = donor_counts.get(donor, 0) + all_counts[sample]
    donor_counts = pd.DataFrame(donor_counts)
    totals = donor_counts.sum(axis=0)
    cpm = donor_counts.div(totals, axis=1) * 1e6
    expression = np.log2(cpm.add(1)).T
    needed = [gene for gene in list(dict.fromkeys(fisus_genes + foxm1_genes + selected_genes)) if gene in expression.columns]
    missing_fisus = [gene for gene in fisus_genes if gene not in expression.columns]
    if missing_fisus:
        raise ValueError(f"Missing bulk FISUS genes: {missing_fisus}")
    scores = score_expression(expression[needed], fisus_genes, foxm1_genes)
    scores = scores.reset_index().rename(columns={"index": "donor"})
    scores["scale"] = "donor_bulk"
    donor_clinical = (
        metadata.groupby("donor", as_index=False)
        .agg(stage=("stage", "first"), lauren=("histology", "first"))
    )
    scores = scores.merge(donor_clinical, on="donor", how="left")
    scores["stage_num"] = scores["stage"].map(stage_number)
    coverage = {
        "bulk_samples": len(metadata),
        "bulk_donors": len(donor_counts.columns),
        "bulk_genes": len(donor_counts.index),
        "fisus_genes_present": len(fisus_genes) - len(missing_fisus),
    }
    return scores, metadata, coverage


def exact_binary_permutation(
    values: np.ndarray,
    group: np.ndarray,
    statistic,
    n_random: int = PERMUTATIONS,
    seed: int = SEED,
) -> float:
    values = np.asarray(values, float)
    group = np.asarray(group, int)
    observed = abs(float(statistic(values, group)))
    n1 = int(group.sum())
    n0 = len(group) - n1
    total = math.comb(len(group), n1)
    if total <= 100000:
        labels = np.zeros(len(group), dtype=int)
        exceed = 0
        for selected in itertools.combinations(range(len(group)), n1):
            labels[:] = 0
            labels[list(selected)] = 1
            exceed += abs(float(statistic(values, labels))) >= observed - 1e-12
        return float(exceed / total)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_random):
        labels = np.zeros(len(group), dtype=int)
        labels[rng.choice(len(group), size=n1, replace=False)] = 1
        exceed += abs(float(statistic(values, labels))) >= observed - 1e-12
    return float((exceed + 1) / (n_random + 1))


def permutation_p(
    values: np.ndarray,
    labels: np.ndarray,
    statistic,
    n_random: int = PERMUTATIONS,
    seed: int = SEED,
) -> float:
    rng = np.random.default_rng(seed)
    observed = abs(float(statistic(values, labels)))
    exceed = 0
    for _ in range(n_random):
        permuted = rng.permutation(labels)
        exceed += abs(float(statistic(values, permuted))) >= observed - 1e-12
    return float((exceed + 1) / (n_random + 1))


def endpoint_frames(
    donor_scores: pd.DataFrame,
    endpoint: str,
) -> tuple[pd.DataFrame, str]:
    frame = donor_scores.copy()
    frame["lauren"] = frame["lauren"].astype(str).str.strip()
    if endpoint == "lauren_diffuse_vs_intestinal":
        frame = frame.loc[frame["lauren"].isin(["Diffuse", "Intestinal"])].copy()
        frame["clinical"] = frame["lauren"].eq("Diffuse").astype(int)
        return frame, "clinical"
    if endpoint == "lauren_diffuse_vs_nondiffuse":
        frame["clinical"] = frame["lauren"].eq("Diffuse").astype(int)
        return frame, "clinical"
    if endpoint == "stage_per_level":
        return frame, "stage_num"
    if endpoint == "stage_iii_vs_i_ii":
        frame["clinical"] = frame["stage_num"].eq(3).astype(int)
        return frame, "clinical"
    if endpoint == "stage_iii_vs_ii":
        frame = frame.loc[frame["stage_num"].isin([2, 3])].copy()
        frame["clinical"] = frame["stage_num"].eq(3).astype(int)
        return frame, "clinical"
    raise ValueError(endpoint)


def fit_effect(
    donor_scores: pd.DataFrame,
    endpoint: str,
    scale: str,
    score_column: str = "FISUS40",
    adjusted: bool = False,
) -> dict[str, object]:
    frame, term = endpoint_frames(donor_scores, endpoint)
    frame = frame.loc[frame["scale"].eq(scale)].copy()
    frame = frame.dropna(subset=[score_column, term])
    if len(frame) < 4:
        return {
            "endpoint": endpoint,
            "scale": scale,
            "score": "composition_adjusted" if adjusted else "unadjusted",
            "n_donors": len(frame),
            "effect": math.nan,
            "outcome_sd": math.nan,
            "standardized_effect": math.nan,
            "ci_low": math.nan,
            "ci_high": math.nan,
            "p_value": math.nan,
            "p_method": "insufficient donors",
        }
    outcome_sd = float(frame[score_column].std(ddof=1))
    if endpoint in {"lauren_diffuse_vs_intestinal", "lauren_diffuse_vs_nondiffuse"}:
        if frame[term].nunique() < 2:
            return {
                "endpoint": endpoint,
                "scale": scale,
                "score": "composition_adjusted" if adjusted else "unadjusted",
                "n_donors": len(frame),
                "effect": math.nan,
                "outcome_sd": outcome_sd,
                "standardized_effect": math.nan,
                "ci_low": math.nan,
                "ci_high": math.nan,
                "p_value": math.nan,
                "p_method": "one clinical group",
            }
    elif frame[term].nunique() < 2:
        return {
            "endpoint": endpoint,
            "scale": scale,
            "score": "composition_adjusted" if adjusted else "unadjusted",
            "n_donors": len(frame),
            "effect": math.nan,
            "outcome_sd": outcome_sd,
            "standardized_effect": math.nan,
            "ci_low": math.nan,
            "ci_high": math.nan,
            "p_value": math.nan,
            "p_method": "one stage group",
        }
    min_group = (
        frame.groupby(term).size().min()
        if frame[term].nunique() == 2
        and set(frame[term].unique()).issubset({0, 1})
        else math.inf
    )
    if adjusted and (len(frame) < 10 or min_group < 3):
        return {
            "endpoint": endpoint,
            "scale": scale,
            "score": "composition_adjusted",
            "n_donors": len(frame),
            "effect": math.nan,
            "outcome_sd": outcome_sd,
            "standardized_effect": math.nan,
            "ci_low": math.nan,
            "ci_high": math.nan,
            "p_value": math.nan,
            "p_method": "not estimable: small clinical strata",
        }
    covariate_list = (
        ["FOXM1_signature", "Epi", "plasma", "chief", "immune", "stromal"]
        if len(frame) >= 17 and min_group >= 4
        else ["Epi", "immune", "stromal"]
    )
    covariates = " + ".join(covariate_list)
    formula = (
        f"{score_column} ~ {term} + {covariates}"
        if adjusted
        else f"{score_column} ~ {term}"
    )
    model = smf.ols(formula, data=frame).fit(cov_type="HC1") if adjusted else smf.ols(
        formula, data=frame
    ).fit()
    coefficient = float(model.params[term])
    ci = model.conf_int().loc[term]
    if adjusted:
        p_value = float(model.pvalues[term])
        p_method = "HC1"
    else:
        if frame[term].nunique() == 2 and set(frame[term].unique()).issubset({0, 1}):
            p_value = exact_binary_permutation(
                frame[score_column].to_numpy(float),
                frame[term].to_numpy(int),
                lambda values, labels: (
                    values[labels == 1].mean() - values[labels == 0].mean()
                ),
            )
            p_method = "exact permutation"
        else:
            p_value = permutation_p(
                frame[score_column].to_numpy(float),
                frame[term].to_numpy(float),
                lambda values, labels: float(
                    np.polyfit(labels, values, 1)[0]
                ),
            )
            p_method = "permutation"
    return {
        "endpoint": endpoint,
        "scale": scale,
        "score": "composition_adjusted" if adjusted else "unadjusted",
        "n_donors": len(frame),
        "effect": coefficient,
        "outcome_sd": outcome_sd,
        "standardized_effect": (
            coefficient / outcome_sd if outcome_sd > 0 else math.nan
        ),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "p_value": p_value,
        "p_method": p_method,
    }


def bootstrap_effect_draws(
    donor_scores: pd.DataFrame,
    endpoint: str,
    scales: list[str],
    score_column: str,
    adjusted: bool,
    draws: int,
    seed: int,
) -> tuple[dict[str, list[float]], list[str]]:
    rng = np.random.default_rng(seed)
    results = {scale: [] for scale in scales}
    wide = donor_scores.pivot_table(
        index=["donor", "stage_num", "lauren"],
        columns="scale",
        values=score_column,
        aggfunc="mean",
    ).reset_index()

    def direct_effect(frame: pd.DataFrame, scale: str) -> float:
        values = frame[scale].to_numpy(float)
        if endpoint == "stage_per_level":
            finite = np.isfinite(values) & np.isfinite(frame["stage_num"])
            if finite.sum() < 4 or frame.loc[finite, "stage_num"].nunique() < 2:
                return math.nan
            return float(
                np.polyfit(
                    frame.loc[finite, "stage_num"].to_numpy(float),
                    values[finite],
                    1,
                )[0]
            )
        labels = frame["clinical"].to_numpy(int)
        finite = np.isfinite(values)
        if finite.sum() < 4 or len(np.unique(labels[finite])) < 2:
            return math.nan
        return float(values[finite][labels[finite] == 1].mean() - values[finite][labels[finite] == 0].mean())

    for _ in range(draws):
        frame, _ = endpoint_frames(wide, endpoint)
        # Binary clinical groups are resampled separately to preserve stratum
        # sizes. Stage trends resample donors and require at least two stages.
        if endpoint in {
            "lauren_diffuse_vs_intestinal",
            "lauren_diffuse_vs_nondiffuse",
            "stage_iii_vs_i_ii",
            "stage_iii_vs_ii",
        }:
            groups = [
                frame.loc[frame["clinical"].eq(0)],
                frame.loc[frame["clinical"].eq(1)],
            ]
            pieces = []
            for group in groups:
                if len(group):
                    pieces.append(
                        group.iloc[
                            rng.choice(len(group), size=len(group), replace=True)
                        ]
                    )
            sample = pd.concat(pieces, ignore_index=True)
        else:
            sample = frame.iloc[
                rng.choice(len(frame), size=len(frame), replace=True)
            ]
            if sample["stage_num"].nunique() < 2:
                continue
        for scale in scales:
            effect = direct_effect(sample, scale)
            if np.isfinite(effect):
                results[scale].append(effect)
    return results, []


def scale_contrasts(
    donor_scores: pd.DataFrame,
    endpoints: list[str],
    scales: list[str],
    score_column: str,
    adjusted: bool,
    seed: int,
) -> pd.DataFrame:
    rows = []
    comparison_map: dict[tuple[str, str], str] = {}
    for later in scales:
        if later != scales[0] and later != "donor_bulk":
            comparison_map[(scales[0], later)] = f"{later}_minus_{scales[0]}"
    if "donor_spatial_pseudobulk" in scales:
        for later in ("patch_7", "patch_19", "patch_37"):
            if later in scales:
                comparison_map[
                    ("donor_spatial_pseudobulk", later)
                ] = f"{later}_minus_donor_spatial_pseudobulk"
    if "donor_bulk" in scales:
        comparison_map[("spot_1", "donor_bulk")] = "donor_bulk_minus_spot_1"
        comparison_map[("patch_37", "donor_bulk")] = "donor_bulk_minus_patch_37"
        comparison_map[
            ("donor_spatial_pseudobulk", "donor_bulk")
        ] = "donor_bulk_minus_donor_spatial_pseudobulk"
    comparisons = [
        (left, right, label)
        for (left, right), label in comparison_map.items()
    ]
    for index, endpoint in enumerate(endpoints):
        draws, _ = bootstrap_effect_draws(
            donor_scores,
            endpoint,
            scales,
            score_column,
            adjusted,
            BOOTSTRAP,
            seed + index * 101 + (17 if adjusted else 0),
        )
        point = {
            scale: fit_effect(
                donor_scores,
                endpoint=endpoint,
                scale=scale,
                score_column=score_column,
                adjusted=adjusted,
            )["effect"]
            for scale in scales
        }
        for earlier, later, label in comparisons:
            if not (np.isfinite(point[earlier]) and np.isfinite(point[later])):
                continue
            differences = np.asarray(draws[later]) - np.asarray(draws[earlier])
            differences = differences[np.isfinite(differences)]
            if len(differences) == 0:
                continue
            observed = float(point[later] - point[earlier])
            rows.append(
                {
                    "endpoint": endpoint,
                    "score": "composition_adjusted" if adjusted else "unadjusted",
                    "comparison": label,
                    "earlier_scale": earlier,
                    "later_scale": later,
                    "earlier_effect": point[earlier],
                    "later_effect": point[later],
                    "effect_change": observed,
                    "ci_low": float(np.quantile(differences, 0.025)),
                    "ci_high": float(np.quantile(differences, 0.975)),
                    "p_bootstrap": float(
                        min(
                            1.0,
                            2
                            * min(
                                np.mean(differences <= 0) + 1 / (len(differences) + 1),
                                np.mean(differences >= 0) + 1 / (len(differences) + 1),
                            ),
                        )
                    ),
                    "n_bootstrap": len(differences),
                }
            )
    return pd.DataFrame(rows)


def donor_score_correlations(donor_scores: pd.DataFrame) -> pd.DataFrame:
    wide = donor_scores.pivot_table(
        index=["donor"], columns="scale", values="FISUS40"
    ).reset_index()
    rows = []
    for left, right in itertools.combinations(
        [scale for scale in SCALE_ORDER if scale in wide.columns], 2
    ):
        valid = wide[[left, right]].dropna()
        if len(valid) < 4:
            continue
        rows.append(
            {
                "scale_x": left,
                "scale_y": right,
                "n_donors": len(valid),
                "pearson_r": float(pearsonr(valid[left], valid[right]).statistic),
                "spearman_rho": float(spearmanr(valid[left], valid[right]).statistic),
                "pearson_p": float(pearsonr(valid[left], valid[right]).pvalue),
                "spearman_p": float(spearmanr(valid[left], valid[right]).pvalue),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    fisus_genes, foxm1_genes, selected_genes = load_gene_inputs()
    donor_metadata = spatial_metadata()
    spots_all = pd.read_csv(SPOTS_PATH, sep="\t")
    n_spatial_observations = int(
        spots_all.loc[spots_all["cohort"].eq("GSE270678")].shape[0]
    )
    cached_scores = OUT / "donor_scale_scores.tsv"
    reuse = os.environ.get("FISUS_REUSE_DONOR_SCORES") == "1"
    if reuse and cached_scores.exists():
        spatial_scores = pd.read_csv(cached_scores, sep="\t")
        spatial_scores = spatial_scores.loc[
            spatial_scores["scale"].ne("donor_bulk")
        ].copy()
        summary_path = OUT / "spatial_observation_summary.tsv"
        observation_summary = (
            pd.read_csv(summary_path, sep="\t")
            if summary_path.exists() and summary_path.stat().st_size > 10
            else pd.DataFrame(
                [
                    {
                        "scale": f"spot_1" if scale == 1 else f"patch_{scale}",
                        "n_observations": n_spatial_observations,
                        "n_donors": int(spatial_scores["donor"].nunique()),
                    }
                    for scale in SCALES
                ]
            )
        )
        spatial_metadata_json = {
            "source": "reused donor-level scores",
            "n_donors": spatial_scores["donor"].nunique(),
        }
    else:
        (
            spatial_scores,
            observation_summary,
            spatial_metadata_json,
        ) = calculate_spatial_scores(
            spots_all, donor_metadata, fisus_genes, foxm1_genes, selected_genes
        )
    bulk_scores, bulk_metadata, bulk_coverage = bulk_donor_scores(
        fisus_genes, foxm1_genes, selected_genes
    )

    all_scores = pd.concat([spatial_scores, bulk_scores], ignore_index=True)
    all_scores = all_scores.drop_duplicates()
    all_scores["lauren"] = all_scores["lauren"].astype(str).str.strip()
    all_scores["stage_num"] = all_scores["stage"].map(stage_number)
    all_scores.to_csv(OUT / "donor_scale_scores.tsv", sep="\t", index=False)

    paired_donors = sorted(bulk_scores["donor"].unique())
    paired_scores = all_scores.loc[all_scores["donor"].isin(paired_donors)].copy()
    paired_scores.to_csv(OUT / "paired_donor_scale_scores.tsv", sep="\t", index=False)

    endpoints = [
        "lauren_diffuse_vs_intestinal",
        "lauren_diffuse_vs_nondiffuse",
        "stage_per_level",
        "stage_iii_vs_i_ii",
        "stage_iii_vs_ii",
    ]
    spatial_scale_names = [
        "spot_1",
        "patch_7",
        "patch_19",
        "patch_37",
        "donor_spatial_pseudobulk",
    ]
    paired_scale_names = spatial_scale_names + ["donor_bulk"]

    effect_rows = []
    for analysis_set, frame, scales in (
        ("all_spatial_donors", spatial_scores, spatial_scale_names),
        ("paired_spatial_and_bulk", paired_scores, paired_scale_names),
    ):
        for endpoint in endpoints:
            for scale in scales:
                for adjusted in (False, True):
                    row = fit_effect(
                        frame,
                        endpoint=endpoint,
                        scale=scale,
                        score_column="FISUS40",
                        adjusted=adjusted,
                    )
                    row["analysis_set"] = analysis_set
                    effect_rows.append(row)
    effects = pd.DataFrame(effect_rows)
    effects["FDR"] = np.nan
    for (analysis_set, score), group in effects.groupby(
        ["analysis_set", "score"]
    ):
        valid = group["p_value"].notna()
        if valid.any():
            effects.loc[group.index[valid], "FDR"] = multipletests(
                group.loc[valid, "p_value"], method="fdr_bh"
            )[1]
    effects["scale"] = pd.Categorical(
        effects["scale"], categories=SCALE_ORDER, ordered=True
    )
    effects = effects.sort_values(
        ["analysis_set", "score", "endpoint", "scale"]
    )
    effects.to_csv(OUT / "clinical_scale_effects.tsv", sep="\t", index=False)

    contrast_frames = []
    for analysis_set, frame, scales, seed in (
        ("all_spatial_donors", spatial_scores, spatial_scale_names, SEED + 100),
        ("paired_spatial_and_bulk", paired_scores, paired_scale_names, SEED + 200),
    ):
        result = scale_contrasts(
            frame,
            endpoints=endpoints,
            scales=scales,
            score_column="FISUS40",
            adjusted=False,
            seed=seed,
        )
        result["analysis_set"] = analysis_set
        contrast_frames.append(result)
    contrasts = pd.concat(contrast_frames, ignore_index=True)
    contrasts["FDR"] = np.nan
    for (analysis_set, score), group in contrasts.groupby(["analysis_set", "score"]):
        valid = group["p_bootstrap"].notna()
        if valid.any():
            contrasts.loc[group.index[valid], "FDR"] = multipletests(
                group.loc[valid, "p_bootstrap"], method="fdr_bh"
            )[1]
    contrasts.to_csv(OUT / "clinical_scale_contrasts.tsv", sep="\t", index=False)

    correlations = donor_score_correlations(all_scores)
    correlations.to_csv(OUT / "donor_scale_correlations.tsv", sep="\t", index=False)

    lauren_rows = []
    stage_rows = []
    for analysis_set, frame in (
        ("all_spatial_donors", spatial_scores),
        ("paired_spatial_and_bulk", paired_scores),
    ):
        for scale, scale_frame in frame.groupby("scale"):
            for group_name, group_frame in scale_frame.groupby("lauren"):
                lauren_rows.append(
                    {
                        "analysis_set": analysis_set,
                        "scale": scale,
                        "lauren": group_name,
                        "n_donors": group_frame["donor"].nunique(),
                        "FISUS40_mean": group_frame["FISUS40"].mean(),
                        "FISUS40_sd": group_frame["FISUS40"].std(ddof=1),
                    }
                )
            for group_name, group_frame in scale_frame.groupby("stage"):
                stage_rows.append(
                    {
                        "analysis_set": analysis_set,
                        "scale": scale,
                        "stage": group_name,
                        "n_donors": group_frame["donor"].nunique(),
                        "FISUS40_mean": group_frame["FISUS40"].mean(),
                        "FISUS40_sd": group_frame["FISUS40"].std(ddof=1),
                    }
                )
    pd.DataFrame(lauren_rows).to_csv(
        OUT / "lauren_group_summary.tsv", sep="\t", index=False
    )
    pd.DataFrame(stage_rows).to_csv(
        OUT / "stage_group_summary.tsv", sep="\t", index=False
    )

    observation_summary.to_csv(
        OUT / "spatial_observation_summary.tsv", sep="\t", index=False
    )
    bulk_metadata.to_csv(OUT / "bulk_sample_metadata.tsv", sep="\t", index=False)

    metadata = {
        "seed": SEED,
        "permutations": PERMUTATIONS,
        "bootstrap_draws": BOOTSTRAP,
        "scales": spatial_scale_names,
        "paired_scales": paired_scale_names,
        "paired_donors": paired_donors,
        "spatial_metadata": spatial_metadata_json,
        "bulk_coverage": bulk_coverage,
        "score_definition": (
            "Genes were log1p-CPM transformed within each section/patch, "
            "then z-scored across all observations at a given scale; FISUS40 "
            "is the equal-weight mean of the 40 frozen genes. Donor summaries "
            "average all spot or patch observations equally within donor and "
            "scale. Donor pseudobulk sums all captured counts within donor."
        ),
        "adjustment": (
            "Composition-adjusted models use FOXM1, epithelial, plasma, chief, "
            "immune and stromal scores when n>=17; otherwise a reduced "
            "epithelial/immune/stromal adjustment is used. Models with fewer "
            "than three donors in a binary clinical stratum are not estimated."
        ),
        "effect_definition": (
            "Primary effects are raw differences in the mean FISUS40 score; "
            "standardized_effect divides by the donor-level outcome SD within "
            "the analysis set and is secondary. Scale contrasts are later-scale "
            "minus earlier-scale raw effects."
        ),
    }
    (OUT / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    checksums = {
        "spatial_spots": sha256(SPOTS_PATH),
        "fisus_manifest": sha256(FISUS_PATH),
        "bulk_metadata": sha256(BULK_METADATA_PATH),
    }
    (OUT / "input_checksums.json").write_text(
        json.dumps(checksums, indent=2), encoding="utf-8"
    )
    print("analysis complete", OUT)


if __name__ == "__main__":
    main()
