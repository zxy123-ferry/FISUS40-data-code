from __future__ import annotations
import os

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/revision_v17_novelty_20261125"))
ADV = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
REG = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))
SOURCE = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1"))
OUT = ROOT / "analysis"
sys.path[:0] = [
    str(ROOT / "scripts"),
    str(ADV / "scripts"),
    str(REG),
    str(SOURCE / "scripts"),
]
import analysis_lib as ars  # noqa: E402
import analyze_foxm1_signature as signature  # noqa: E402
import independent_bulk_holdout as holdout  # noqa: E402
import novelty_bulk_analysis as nb  # noqa: E402
from discover_residual_K_regulators import residualize  # noqa: E402


def fisher_combine(rhos: np.ndarray, ns: np.ndarray) -> tuple[float, float, int]:
    valid = np.isfinite(rhos)
    if valid.sum() == 0:
        return np.nan, np.nan, 0
    weights = np.maximum(ns[valid] - 3, 1)
    z = np.arctanh(np.clip(rhos[valid], -0.999, 0.999))
    mean_z = float(np.sum(z * weights) / np.sum(weights))
    se = float(np.sqrt(1 / np.sum(weights)))
    p = float(2 * (1 - 0.5 * (1 + math.erf(abs(mean_z / se) / math.sqrt(2)))))
    return float(np.tanh(mean_z)), p, int(valid.sum())


def load_discovery(
    foxm1_genes: list[str],
    gene_sets: dict[str, list[str]],
    candidates: list[str],
):
    records = []
    for cohort in signature.BULK_COHORTS:
        expression = signature.load_expression(
            signature.PROCESSED / f"{cohort}_gene_expression.csv.gz"
        )
        expression = nb.normalize_gene_index(expression)
        z = nb.zscore_rows(expression)
        scores = holdout.score_expression(expression, foxm1_genes, gene_sets)
        scores["axis_score"] = nb.mean_score(z, nb.AXIS)
        scores["immune"] = nb.mean_score(
            z, ["PTPRC", "CD3D", "CD3E", "CD2", "CD14", "LYZ", "CD68"]
        )
        scores["stromal"] = nb.mean_score(
            z, ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FN1", "ACTA2", "PDGFRB"]
        )
        scores["endothelial"] = nb.mean_score(
            z, ["PECAM1", "VWF", "KDR", "EMCN"]
        )
        covariates = scores[
            [
                "FOXM1_signature",
                "E2F",
                "MYC",
                "Epi",
                "axis_score",
                "immune",
                "stromal",
                "endothelial",
            ]
        ].to_numpy(float)
        residual = residualize(
            scores["K_leave_signature_out"].to_numpy(float), covariates
        )
        present = [gene for gene in candidates if gene in z.index]
        values = z.loc[present].to_numpy(float)
        gene_ranks = np.apply_along_axis(rankdata, 1, values)
        gene_ranks = gene_ranks - gene_ranks.mean(axis=1, keepdims=True)
        gene_sd = gene_ranks.std(axis=1, keepdims=True)
        gene_ranks = np.divide(
            gene_ranks,
            gene_sd,
            out=np.zeros_like(gene_ranks),
            where=gene_sd > 0,
        )
        records.append(
            {
                "cohort": cohort,
                "n": len(residual),
                "genes": present,
                "gene_ranks": gene_ranks,
                "residual_rank": rankdata(residual),
            }
        )
    return records


def aggregate_selection(records, candidate_to_program, residual_ranks=None):
    gene_stats = {}
    for record in records:
        ranks = record["gene_ranks"]
        y = (
            residual_ranks[record["cohort"]]
            if residual_ranks is not None
            else record["residual_rank"]
        )
        y = y - y.mean()
        y = y / y.std(ddof=0)
        rhos = ranks @ y / len(y)
        for gene, rho in zip(record["genes"], rhos):
            gene_stats.setdefault(gene, []).append((rho, record["n"]))
    rows = []
    for gene, values in gene_stats.items():
        rhos = np.array([x[0] for x in values])
        ns = np.array([x[1] for x in values])
        combined, p, k = fisher_combine(rhos, ns)
        rows.append(
            {
                "gene": gene,
                "program": candidate_to_program[gene],
                "k_cohorts": k,
                "positive_cohorts": int((rhos > 0).sum()),
                "estimate_rho": combined,
                "p": p,
            }
        )
    return pd.DataFrame(rows)


def select_signature(meta: pd.DataFrame) -> list[str]:
    selected = []
    for program, frame in meta.groupby("program"):
        eligible = frame[frame["k_cohorts"].ge(8)].sort_values(
            ["estimate_rho", "positive_cohorts", "k_cohorts"],
            ascending=False,
        )
        if len(eligible) < 20:
            return []
        selected += eligible.head(20)["gene"].tolist()
    return selected


def prepare_holdouts(holdouts):
    return {
        cohort: (nb.zscore_rows(expression), frame)
        for cohort, (expression, frame) in holdouts.items()
    }


def holdout_statistic(genes: list[str], prepared) -> tuple[float, list[float]]:
    rhos = []
    ns = []
    for cohort, (z, frame) in prepared.items():
        score = nb.mean_score(z, genes)
        common = score.index.intersection(frame.index)
        if len(common) < 20:
            rhos.append(np.nan)
            ns.append(len(common))
            continue
        rho, _ = spearmanr(score.loc[common], frame.loc[common, "K_FISUS40_residual"])
        rhos.append(float(rho))
        ns.append(len(common))
    combined, _, _ = fisher_combine(np.asarray(rhos), np.asarray(ns))
    return combined, rhos


def main() -> None:
    gene_sets = ars.read_gmt()
    signature_table = pd.read_csv(
        REG / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    )
    foxm1_genes = signature_table[
        signature_table["signature"].eq("FOXM1_activity_primary")
    ]["gene"].tolist()
    excluded = (
        set(foxm1_genes)
        | set(nb.AXIS)
        | set(gene_sets["Glycolysis"])
        | set(gene_sets["CELL_CYCLE"])
        | set(gene_sets["E2F Targets"])
        | set(gene_sets["Myc Targets V1"])
        | set(gene_sets["Myc Targets V2"])
    )
    program_genes = {
        "Protein Secretion": [
            gene for gene in gene_sets["Protein Secretion"] if gene not in excluded
        ],
        "UPR": [
            gene
            for gene in gene_sets["Unfolded Protein Response"]
            if gene not in excluded
        ],
    }
    candidate_to_program = {
        gene: program
        for program, genes in program_genes.items()
        for gene in genes
    }
    candidates = sorted(candidate_to_program)
    records = load_discovery(foxm1_genes, gene_sets, candidates)
    observed_meta = aggregate_selection(records, candidate_to_program)
    observed_meta.to_csv(OUT / "selection_aware_observed_gene_meta.tsv", sep="\t", index=False)
    observed_signature = select_signature(observed_meta)
    frozen = pd.read_csv(
        ADV / "analysis" / "FISUS40_frozen_genes.tsv", sep="\t"
    )["gene"].tolist()
    holdouts = prepare_holdouts(nb.load_holdouts())
    observed_frozen, frozen_rhos = holdout_statistic(frozen, holdouts)
    observed_reselected, reselected_rhos = holdout_statistic(
        observed_signature, holdouts
    )

    rng = np.random.default_rng(20261311)
    permutations = 500
    null_stats = []
    frequencies = {}
    for permutation in range(permutations):
        permuted_ranks = {
            record["cohort"]: rng.permutation(record["residual_rank"])
            for record in records
        }
        meta = aggregate_selection(records, candidate_to_program, permuted_ranks)
        genes = select_signature(meta)
        for gene in genes:
            frequencies[gene] = frequencies.get(gene, 0) + 1
        statistic, _ = holdout_statistic(genes, holdouts) if genes else (np.nan, [])
        null_stats.append(statistic)
        if (permutation + 1) % 25 == 0:
            print("permutation", permutation + 1, flush=True)
    null_stats = np.asarray(null_stats, dtype=float)
    valid = null_stats[np.isfinite(null_stats)]
    result = pd.DataFrame(
        [
            {
                "observed_FISUS40_meta_rho": observed_frozen,
                "observed_reselected_meta_rho": observed_reselected,
                "null_mean": float(valid.mean()),
                "null_sd": float(valid.std(ddof=1)),
                "z": float((observed_frozen - valid.mean()) / valid.std(ddof=1)),
                "empirical_p": float(
                    (np.sum(valid >= observed_frozen) + 1) / (len(valid) + 1)
                ),
                "permutations": permutations,
                "valid_permutations": len(valid),
                "holdout_rhos_GSE84437_GSE208099_TCGA": json.dumps(frozen_rhos),
                "reselected_holdout_rhos": json.dumps(reselected_rhos),
            }
        ]
    )
    result.to_csv(OUT / "selection_aware_null_summary.tsv", sep="\t", index=False)
    freq = pd.DataFrame(
        [
            {
                "gene": gene,
                "selection_frequency": count / permutations,
                "program": candidate_to_program.get(gene, ""),
            }
            for gene, count in frequencies.items()
        ]
    ).sort_values("selection_frequency", ascending=False)
    freq.to_csv(OUT / "selection_aware_gene_frequencies.tsv", sep="\t", index=False)
    pd.DataFrame({"null_meta_rho": null_stats}).to_csv(
        OUT / "selection_aware_null_distribution.tsv",
        sep="\t",
        index=False,
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
