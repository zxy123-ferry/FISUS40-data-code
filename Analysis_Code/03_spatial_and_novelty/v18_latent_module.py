from __future__ import annotations
import os

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import nnls
from scipy.stats import spearmanr
from sklearn.decomposition import NMF


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/revision_v17_novelty_20261125"))
V18 = ROOT / "v18_stats_bridge_20261126"
OUT = V18 / "analysis"
V17 = ROOT / "package_taxonomy_v4_20261126_final"
ADV = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
REG = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))
SOURCE = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1"))

sys.path[:0] = [
    str(V17 / "scripts"),
    str(ADV / "scripts"),
    str(REG),
    str(SOURCE / "scripts"),
]
import analysis_lib as ars  # noqa: E402
import analyze_foxm1_signature as signature  # noqa: E402
import novelty_bulk_analysis as nb  # noqa: E402


def rank_matrix(gene_by_sample: pd.DataFrame) -> pd.DataFrame:
    return gene_by_sample.rank(axis=1, pct=True).fillna(0.0)


def discovery_covariates(
    expression: pd.DataFrame,
    gene_sets: dict[str, list[str]],
    foxm1_genes: list[str],
) -> pd.DataFrame:
    z = nb.zscore_rows(expression)
    frame = pd.DataFrame(index=expression.columns)
    frame["G"] = nb.mean_score(z, gene_sets["Glycolysis"])
    frame["C"] = nb.mean_score(z, gene_sets["CELL_CYCLE"])
    frame["K"] = np.minimum(frame["G"], frame["C"])
    frame["FOXM1_signature"] = nb.mean_score(z, foxm1_genes)
    frame["E2F"] = nb.mean_score(z, gene_sets["E2F Targets"])
    frame["MYC"] = mean_of_available(
        z,
        [
            *gene_sets["Myc Targets V1"],
            *gene_sets["Myc Targets V2"],
        ],
    )
    frame["Epi"] = nb.mean_score(
        z, ["EPCAM", "KRT7", "KRT8", "KRT18", "KRT19"]
    )
    frame["axis"] = nb.mean_score(z, nb.AXIS)
    frame["immune"] = nb.mean_score(
        z, ["PTPRC", "CD3D", "CD3E", "CD2", "CD14", "LYZ", "CD68"]
    )
    frame["stromal"] = nb.mean_score(z, nb.CAF)
    frame["endothelial"] = nb.mean_score(z, nb.ENDOTHELIAL)
    design = sm.add_constant(
        frame[
            [
                "FOXM1_signature",
                "E2F",
                "MYC",
                "Epi",
                "axis",
                "immune",
                "stromal",
                "endothelial",
            ]
        ],
        has_constant="add",
    )
    frame["residual_K"] = sm.OLS(frame["K"], design).fit().resid
    return frame


def mean_of_available(z: pd.DataFrame, genes: list[str]) -> pd.Series:
    present = [gene for gene in dict.fromkeys(genes) if gene in z.index]
    if not present:
        return pd.Series(0.0, index=z.columns)
    return z.loc[present].mean(axis=0)


def build_discovery(
    gene_sets: dict[str, list[str]],
    foxm1_genes: list[str],
    candidate_genes: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, pd.DataFrame]]:
    matrices = []
    metadata = []
    cohort_matrices = {}
    for cohort in signature.BULK_COHORTS:
        expression = signature.load_expression(
            signature.PROCESSED / f"{cohort}_gene_expression.csv.gz"
        )
        expression = nb.normalize_gene_index(expression)
        rank = rank_matrix(expression)
        cohort_matrices[cohort] = rank
        present = [gene for gene in candidate_genes if gene in rank.index]
        matrices.append(rank.loc[present])
        covariates = discovery_covariates(
            expression, gene_sets, foxm1_genes
        )
        covariates["cohort"] = cohort
        covariates["sample"] = covariates.index.astype(str)
        metadata.append(covariates.reset_index(drop=True))
    counts = pd.concat(
        [
            pd.Series(matrix.index, name="gene").value_counts()
            for matrix in matrices
        ],
        axis=1,
    ).fillna(0).sum(axis=1)
    stable_genes = sorted(counts[counts >= 8].index)
    aligned = []
    for cohort in signature.BULK_COHORTS:
        rank = cohort_matrices[cohort]
        present = [gene for gene in stable_genes if gene in rank.index]
        values = rank.loc[present].copy()
        if len(present) < len(stable_genes):
            for gene in set(stable_genes) - set(present):
                values.loc[gene] = 0.5
        aligned.append(values.loc[stable_genes])
    combined = pd.concat(aligned, axis=1).fillna(0.5)
    return combined.T, pd.concat(metadata, ignore_index=True), stable_genes, cohort_matrices


def choose_components(
    x: np.ndarray,
    k_values: list[int],
    seed: int = 20261126,
) -> tuple[int, pd.DataFrame]:
    rows = []
    previous = np.inf
    for components in k_values:
        model = NMF(
            n_components=components,
            init="nndsvda",
            beta_loss="frobenius",
            solver="mu",
            max_iter=1200,
            random_state=seed,
            tol=1e-5,
        )
        model.fit(x)
        error = float(model.reconstruction_err_)
        improvement = (
            (previous - error) / previous
            if np.isfinite(previous) and previous > 0
            else np.nan
        )
        rows.append(
            {
                "n_components": components,
                "reconstruction_error": error,
                "relative_improvement": improvement,
            }
        )
        previous = error
    metrics = pd.DataFrame(rows)
    # Select the largest model before relative improvement falls below 2%.
    candidates = metrics.loc[
        metrics["relative_improvement"].notna()
        & metrics["relative_improvement"].lt(0.02)
    ]
    if candidates.empty:
        selected = int(metrics.iloc[-1]["n_components"])
    else:
        selected = int(max(2, candidates.iloc[0]["n_components"] - 1))
    return selected, metrics


def module_scores_from_model(
    component_loadings: np.ndarray,
    expression: pd.DataFrame,
    genes: list[str],
) -> np.ndarray:
    rank = rank_matrix(expression)
    values = rank.reindex(genes).fillna(0.5).to_numpy(float).T
    scores = np.zeros((values.shape[0], component_loadings.shape[1]))
    for index, row in enumerate(values):
        scores[index], _ = nnls(component_loadings, row, maxiter=10000)
    return scores


def evaluate_holdouts(
    component_loadings: np.ndarray,
    stable_genes: list[str],
) -> pd.DataFrame:
    holdouts = nb.load_holdouts()
    rows = []
    for cohort, (expression, frame) in holdouts.items():
        scores = module_scores_from_model(
            component_loadings, expression, stable_genes
        )
        common = frame.index.intersection(expression.columns)
        common_scores = expression.columns
        position = {sample: index for index, sample in enumerate(common_scores)}
        selected = np.array([position[sample] for sample in common], dtype=int)
        for component in range(scores.shape[1]):
            module_score = scores[selected, component]
            residual_rho, residual_p = spearmanr(
                module_score, frame.loc[common, "K_FISUS40_residual"]
            )
            fisus_rho, fisus_p = spearmanr(
                module_score, frame.loc[common, "FISUS40"]
            )
            rows.append(
                {
                    "cohort": cohort,
                    "component": component + 1,
                    "n": len(common),
                    "rho_residual_K": float(residual_rho),
                    "p_residual_K": float(residual_p),
                    "rho_FISUS40": float(fisus_rho),
                    "p_FISUS40": float(fisus_p),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gene_sets = ars.read_gmt()
    fisus_genes = pd.read_csv(
        ADV / "analysis" / "FISUS40_frozen_genes.tsv", sep="\t"
    )["gene"].tolist()
    signature_table = pd.read_csv(
        REG / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    )
    foxm1_genes = signature_table.loc[
        signature_table["signature"].eq("FOXM1_activity_primary"), "gene"
    ].tolist()

    excluded = (
        set(foxm1_genes)
        | set(nb.AXIS)
        | set(gene_sets["Glycolysis"])
        | set(gene_sets["CELL_CYCLE"])
        | set(gene_sets["E2F Targets"])
        | set(gene_sets["Myc Targets V1"])
        | set(gene_sets["Myc Targets V2"])
    )
    candidates = sorted(
        (
            set(gene_sets["Protein Secretion"])
            | set(gene_sets["Unfolded Protein Response"])
        )
        - excluded
    )

    x, metadata, stable_genes, _ = build_discovery(
        gene_sets, foxm1_genes, candidates
    )
    selected_k, k_metrics = choose_components(
        x.to_numpy(float), [2, 3, 4, 5, 6, 7, 8]
    )
    model = NMF(
        n_components=selected_k,
        init="nndsvda",
        beta_loss="frobenius",
        solver="mu",
        max_iter=2000,
        random_state=20261126,
        tol=1e-5,
    )
    sample_scores = model.fit_transform(x.to_numpy(float))
    loadings = model.components_.T

    discovery_scores = pd.DataFrame(
        sample_scores,
        columns=[f"module_{index + 1}" for index in range(selected_k)],
    )
    discovery_scores["cohort"] = metadata["cohort"].to_numpy()
    discovery_scores["sample"] = metadata["sample"].to_numpy()
    discovery_scores["residual_K"] = metadata["residual_K"].to_numpy()
    discovery_scores["K"] = metadata["K"].to_numpy()

    discovery_correlations = []
    for component in [f"module_{index + 1}" for index in range(selected_k)]:
        rho, p = spearmanr(
            discovery_scores[component], discovery_scores["residual_K"]
        )
        discovery_correlations.append(
            {
                "component": int(component.split("_")[1]),
                "rho_residual_K": float(rho),
                "p_residual_K": float(p),
            }
        )
    discovery_correlations = pd.DataFrame(discovery_correlations)
    eligible = discovery_correlations.loc[
        discovery_correlations["rho_residual_K"].gt(0)
    ]
    selected_component = int(
        eligible.sort_values("rho_residual_K", ascending=False)
        .iloc[0]["component"]
        if len(eligible)
        else discovery_correlations.sort_values("p_residual_K").iloc[0]["component"]
    )

    selected_loadings = loadings[:, [selected_component - 1]]
    selected_weights = pd.DataFrame(
        {
            "gene": stable_genes,
            "loading": selected_loadings[:, 0],
        }
    ).sort_values("loading", ascending=False)
    selected_weights["within_FISUS40"] = selected_weights["gene"].isin(
        fisus_genes
    )
    selected_weights.to_csv(
        OUT / "v18_latent_component_loadings.tsv", sep="\t", index=False
    )

    holdout = evaluate_holdouts(selected_loadings, stable_genes)
    holdout = holdout.rename(columns={"component": "selected_component"})
    holdout["selected_component"] = selected_component
    holdout.to_csv(
        OUT / "v18_latent_holdout_validation.tsv", sep="\t", index=False
    )

    discovery_correlations["selected"] = (
        discovery_correlations["component"].eq(selected_component)
    )
    discovery_correlations.to_csv(
        OUT / "v18_latent_discovery_correlations.tsv",
        sep="\t",
        index=False,
    )
    k_metrics.to_csv(
        OUT / "v18_latent_component_selection.tsv", sep="\t", index=False
    )
    discovery_scores.to_csv(
        OUT / "v18_latent_discovery_scores.tsv", sep="\t", index=False
    )

    summary = {
        "cohorts": signature.BULK_COHORTS,
        "candidate_genes": len(candidates),
        "stable_genes_measured_in_8_of_9": len(stable_genes),
        "selected_k": selected_k,
        "selected_component": selected_component,
        "selected_component_discovery_rho": float(
            discovery_correlations.loc[
                discovery_correlations["component"].eq(selected_component),
                "rho_residual_K",
            ].iloc[0]
        ),
        "selected_component_fisus_gene_overlap": int(
            selected_weights["within_FISUS40"].sum()
        ),
        "holdout_min_residual_rho": float(holdout["rho_residual_K"].min()),
        "holdout_max_residual_rho": float(holdout["rho_residual_K"].max()),
        "holdout_min_fisus_rho": float(holdout["rho_FISUS40"].min()),
        "holdout_max_fisus_rho": float(holdout["rho_FISUS40"].max()),
    }
    (OUT / "v18_latent_module_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print("\nComponent selection:")
    print(k_metrics.to_string(index=False))
    print("\nDiscovery component correlations:")
    print(discovery_correlations.to_string(index=False))
    print("\nHoldout validation:")
    print(holdout.to_string(index=False))
    print("\nTop selected loadings:")
    print(selected_weights.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
