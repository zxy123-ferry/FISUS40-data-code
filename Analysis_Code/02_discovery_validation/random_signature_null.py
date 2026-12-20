from __future__ import annotations
import os

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm, spearmanr


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
REGULATOR = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))
SOURCE = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1"))
OUT = ROOT / "analysis"
sys.path.insert(0, str(REGULATOR))
sys.path.insert(0, str(SOURCE / "scripts"))
import analyze_foxm1_signature as signature  # noqa: E402
import analysis_lib as ars  # noqa: E402


def feature_bins(values: np.ndarray, n_bins: int = 10) -> np.ndarray:
    ranks = pd.Series(values).rank(method="first").to_numpy()
    bins = np.floor((ranks - 1) / len(ranks) * n_bins).astype(int)
    return np.clip(bins, 0, n_bins - 1)


def build_bins(
    expression_z: pd.DataFrame,
    true_genes: list[str],
    signature_genes: set[str],
    gc_genes: set[str],
) -> tuple[list[list[int]], dict[str, int]]:
    values = expression_z.to_numpy(dtype=np.float32)
    mean_rank = feature_bins(values.mean(axis=1))
    variance_rank = feature_bins(values.var(axis=1))
    detection_rank = feature_bins((values > 0).mean(axis=1))
    gene_to_index = {gene: index for index, gene in enumerate(expression_z.index)}
    category = np.array(
        ["gc" if gene in gc_genes else "non_gc" for gene in expression_z.index]
    )
    excluded = set(true_genes) | set(signature_genes) | signature.AXIS_GENES
    candidate = np.array(
        [gene not in excluded for gene in expression_z.index], dtype=bool
    )
    keys = np.array(
        [
            f"{category[i]}:{mean_rank[i]}:{variance_rank[i]}:{detection_rank[i]}"
            for i in range(len(expression_z.index))
        ]
    )
    category_pools = {
        cat: np.where(candidate & (category == cat))[0]
        for cat in ["gc", "non_gc"]
    }
    bins: dict[str, np.ndarray] = {}
    for key in np.unique(keys[candidate]):
        bins[key] = np.where(candidate & (keys == key))[0]
    selected_bins = []
    fallback_counts = {"same_bin": 0, "category_fallback": 0}
    for gene in true_genes:
        index = gene_to_index[gene]
        key = keys[index]
        cat = category[index]
        if key in bins and len(bins[key]) >= 5:
            selected_bins.append(bins[key])
            fallback_counts["same_bin"] += 1
        else:
            selected_bins.append(category_pools[cat])
            fallback_counts["category_fallback"] += 1
    return selected_bins, fallback_counts


def simulate_cohort(
    cohort: str,
    permutations: int,
    gene_sets: dict[str, list[str]],
    signature_df: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[dict[str, object], np.ndarray]:
    true_genes_all = signature_df[
        signature_df["signature"].eq("FOXM1_activity_primary")
    ]["gene"].tolist()
    expression = signature.load_expression(
        signature.PROCESSED / f"{cohort}_gene_expression.csv.gz"
    )
    expression_z = ars.zscore_rows(expression)
    true_genes = [gene for gene in true_genes_all if gene in expression_z.index]
    gc_genes = set(gene_sets["Glycolysis"]) | set(gene_sets["CELL_CYCLE"])
    signature_genes = set(signature_df["gene"])
    true_score = expression_z.loc[true_genes].mean(axis=0)
    G_score = signature.module_z(expression_z, gene_sets["Glycolysis"])
    C_score = signature.module_z(expression_z, gene_sets["CELL_CYCLE"])
    excluded = set(true_genes_all) | signature.AXIS_GENES
    G_hold = signature.module_z(
        expression_z,
        [gene for gene in gene_sets["Glycolysis"] if gene not in excluded],
    )
    C_hold = signature.module_z(
        expression_z,
        [gene for gene in gene_sets["CELL_CYCLE"] if gene not in excluded],
    )
    K_hold = np.minimum(G_hold, C_hold)
    true_rho = float(spearmanr(true_score, K_hold).statistic)

    bins, fallback = build_bins(
        expression_z, true_genes, signature_genes, gc_genes
    )
    row_indices = []
    col_indices = []
    for permutation in range(permutations):
        chosen = set()
        for candidates in bins:
            for _ in range(20):
                index = int(rng.choice(candidates))
                if index not in chosen:
                    chosen.add(index)
                    break
            else:
                index = int(rng.choice(candidates))
                chosen.add(index)
        for index in chosen:
            row_indices.append(index)
            col_indices.append(permutation)
    values = np.ones(len(row_indices), dtype=np.float32)
    membership = sparse.csc_matrix(
        (values, (row_indices, col_indices)),
        shape=(len(expression_z.index), permutations),
    )
    null_scores = np.asarray(expression_z.to_numpy(dtype=np.float32).T @ membership)
    null_scores /= len(true_genes)
    centered_scores = null_scores - null_scores.mean(axis=0, keepdims=True)
    centered_k = K_hold.to_numpy() - K_hold.mean()
    numerator = centered_scores.T @ centered_k
    denominator = np.sqrt((centered_scores**2).sum(axis=0) * (centered_k**2).sum())
    null_rhos = numerator / denominator
    z_score = (true_rho - null_rhos.mean()) / null_rhos.std(ddof=1)
    p_greater = (np.sum(null_rhos >= true_rho) + 1) / (permutations + 1)
    summary = {
        "cohort": cohort,
        "n_samples": expression.shape[1],
        "n_signature_genes_present": len(true_genes),
        "n_gc_signature_genes": sum(gene in gc_genes for gene in true_genes),
        "true_rho": true_rho,
        "null_mean": float(null_rhos.mean()),
        "null_sd": float(null_rhos.std(ddof=1)),
        "z_score": float(z_score),
        "empirical_p_greater": float(p_greater),
        "same_bin_matches": fallback["same_bin"],
        "category_fallback_matches": fallback["category_fallback"],
    }
    return summary, null_rhos


def random_effects_rho(rhos: np.ndarray, ns: np.ndarray) -> float:
    effects = np.arctanh(np.clip(rhos, -0.999999, 0.999999))
    variances = 1 / (ns - 3)
    fixed_weights = 1 / variances
    fixed_mean = np.sum(fixed_weights * effects) / np.sum(fixed_weights)
    q = np.sum(fixed_weights * (effects - fixed_mean) ** 2)
    denominator = np.sum(fixed_weights) - np.sum(fixed_weights**2) / np.sum(
        fixed_weights
    )
    tau2 = max(0.0, (q - (len(effects) - 1)) / denominator)
    weights = 1 / (variances + tau2)
    return float(np.tanh(np.sum(weights * effects) / np.sum(weights)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--permutations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gene_sets = ars.read_gmt()
    signature_df = pd.read_csv(
        REGULATOR / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    )
    rng = np.random.default_rng(args.seed)
    summaries = []
    cohort_null = {}
    for cohort in signature.BULK_COHORTS:
        summary, null_rhos = simulate_cohort(
            cohort,
            args.permutations,
            gene_sets,
            signature_df,
            rng,
        )
        summaries.append(summary)
        cohort_null[cohort] = null_rhos
        print(cohort, summary)

    cohort_summary = pd.DataFrame(summaries)
    cohort_summary["FDR"] = cohort_summary["empirical_p_greater"].rank(
        method="min"
    ) / len(cohort_summary)
    cohort_summary.to_csv(
        OUT / "FOXM1_random_signature_null_cohorts.tsv",
        sep="\t",
        index=False,
    )
    null_matrix = np.vstack([cohort_null[cohort] for cohort in signature.BULK_COHORTS])
    pd.DataFrame(
        {
            "cohort": np.repeat(signature.BULK_COHORTS, args.permutations),
            "permutation": np.tile(np.arange(args.permutations), len(signature.BULK_COHORTS)),
            "rho": null_matrix.reshape(-1),
        }
    ).to_csv(
        OUT / "FOXM1_random_signature_null_distribution.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    ns = cohort_summary["n_samples"].to_numpy()
    null_meta = np.array(
        [
            random_effects_rho(
                np.array([cohort_null[cohort][permutation] for cohort in signature.BULK_COHORTS]),
                ns,
            )
            for permutation in range(args.permutations)
        ]
    )
    true_meta = pd.read_csv(
        REGULATOR / "signature_analysis" / "FOXM1_activity_signature_bulk_meta.tsv",
        sep="\t",
    )
    true_rho = float(
        true_meta[
            true_meta["signature"].eq("FOXM1_activity_primary")
            & true_meta["trait"].eq("K_leave_signature_out")
        ]["pooled_rho"].iloc[0]
    )
    meta_summary = pd.DataFrame(
        [
            {
                "true_meta_rho": true_rho,
                "null_meta_mean": null_meta.mean(),
                "null_meta_sd": null_meta.std(ddof=1),
                "z_score": (true_rho - null_meta.mean()) / null_meta.std(ddof=1),
                "empirical_p_greater": (np.sum(null_meta >= true_rho) + 1)
                / (args.permutations + 1),
                "permutations_per_cohort": args.permutations,
            }
        ]
    )
    meta_summary.to_csv(
        OUT / "FOXM1_random_signature_null_meta.tsv",
        sep="\t",
        index=False,
    )
    print(meta_summary.to_string(index=False))


if __name__ == "__main__":
    main()
