from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
REGULATOR = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))
SOURCE = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1"))
OUT = ROOT / "analysis"
sys.path[:0] = [str(REGULATOR), str(SOURCE / "scripts")]
import analysis_lib as ars  # noqa: E402
import analyze_foxm1_signature as signature  # noqa: E402
import importlib.util


def z_rows(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(how="all")
    frame = frame.apply(lambda row: row.fillna(row.median()), axis=1)
    if float(frame.min().min()) >= 0 and float(frame.max().max()) > 30:
        frame = np.log2(frame.clip(lower=0) + 1)
    return frame.sub(frame.mean(axis=1), axis=0).div(
        frame.std(axis=1).replace(0, np.nan), axis=0
    ).fillna(0)


def score_expression(
    expression: pd.DataFrame,
    signature_genes: list[str],
    gene_sets: dict[str, list[str]],
) -> pd.DataFrame:
    expression.index = expression.index.astype(str).str.upper()
    expression = expression.groupby(level=0).mean()
    z = z_rows(expression)
    output = pd.DataFrame(index=z.columns)
    for name, genes in {
        "G": gene_sets["Glycolysis"],
        "C": gene_sets["CELL_CYCLE"],
        "E2F": gene_sets["E2F Targets"],
        "G2M": gene_sets["G2-M Checkpoint"],
        "MYC": gene_sets["Myc Targets V1"],
        "Epi": ["EPCAM", "KRT7", "KRT8", "KRT18", "KRT19"],
        "FOXM1_signature": signature_genes,
    }.items():
        present = [gene for gene in genes if gene in z.index]
        minimum = 5 if name != "Foxm1_signature" else 10
        if len(present) < minimum:
            raise ValueError(f"{name}: only {len(present)} genes present")
        output[name] = z.loc[present].mean(axis=0)
    output["proliferation"] = (output["E2F"] + output["G2M"]) / 2
    output["Global"] = z.mean(axis=0)
    excluded = set(signature_genes) | signature.AXIS_GENES
    g_hold_genes = [
        gene
        for gene in gene_sets["Glycolysis"]
        if gene not in excluded and gene in z.index
    ]
    c_hold_genes = [
        gene
        for gene in gene_sets["CELL_CYCLE"]
        if gene not in excluded and gene in z.index
    ]
    if len(g_hold_genes) < 5 or len(c_hold_genes) < 5:
        raise ValueError("Insufficient held-out G/C gene coverage")
    g_hold = z.loc[g_hold_genes].mean(axis=0)
    c_hold = z.loc[c_hold_genes].mean(axis=0)
    output["K_leave_signature_out"] = np.minimum(g_hold, c_hold)
    return output


def load_tcga() -> pd.DataFrame:
    long = pd.read_csv(
        SOURCE / "data" / "external" / "stad_tcga_rna_seq_v2_long.tsv",
        sep="\t",
        usecols=["entrezGeneId", "sampleId", "value"],
    )
    gene_map = pd.read_csv(
        SOURCE / "data" / "external" / "stad_tcga_gene_map.tsv", sep="\t"
    )
    long = long.merge(
        gene_map[["entrezGeneId", "hugoGeneSymbol"]],
        on="entrezGeneId",
        how="left",
    )
    return long.pivot_table(
        index="hugoGeneSymbol",
        columns="sampleId",
        values="value",
        aggfunc="mean",
    )


def load_gse84437() -> tuple[pd.DataFrame, pd.DataFrame]:
    module_path = SOURCE / "scripts" / "36_analyze_round2_new.py"
    spec = importlib.util.spec_from_file_location("round2_new", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    expression, metadata, _ = module.read_cohort("GSE84437")
    return expression, metadata


def load_gse208099() -> tuple[pd.DataFrame, pd.DataFrame]:
    matrix, metadata = ars.read_series_matrix(
        SOURCE
        / "data"
        / "external"
        / "dataset_search_round2_20261118"
        / "raw"
        / "GSE208099_series_matrix.txt.gz"
    )
    mapping = SOURCE / "data" / "external" / "dataset_search_round2_20261118" / "raw" / "GPL21185_derived_mapping.tsv"
    probe_map = ars.read_platform_mapping(mapping)
    expression = ars.collapse_to_genes(matrix, probe_map)
    return expression, metadata


def adjusted_partial(
    values: pd.DataFrame,
    covariates: list[str],
) -> dict[str, float]:
    y = values["K_leave_signature_out"].to_numpy(float)
    x = values["FOXM1_signature"].to_numpy(float)
    design = sm.add_constant(values[covariates].to_numpy(float))
    y_resid = sm.OLS(y, design).fit().resid
    x_resid = sm.OLS(x, design).fit().resid
    rho, p_value = spearmanr(x_resid, y_resid)
    return {
        "partial_rho_adjusted": rho,
        "partial_p_adjusted": p_value,
        "adjustment_covariates": "+".join(covariates),
    }


def matched_signature_null(
    input_expression: pd.DataFrame,
    values: pd.DataFrame,
    gene_sets: dict[str, list[str]],
    signature_genes: list[str],
    permutations: int = 1_000,
    seed: int = 20261125,
) -> dict[str, float]:
    """Test whether the frozen signature exceeds expression-matched sets."""
    expression = input_expression.copy()
    expression.index = expression.index.astype(str).str.upper()
    expression = expression.groupby(level=0).mean()
    expression = expression.replace([np.inf, -np.inf], np.nan)
    expression = expression.apply(lambda row: row.fillna(row.median()), axis=1)
    z = z_rows(expression)
    true_present = [gene for gene in signature_genes if gene in z.index]
    if len(true_present) < 20:
        return {
            "matched_null_mean_rho": np.nan,
            "matched_null_sd_rho": np.nan,
            "matched_null_z": np.nan,
            "matched_null_empirical_p": np.nan,
        }
    gc_genes = set(gene_sets["Glycolysis"]) | set(gene_sets["CELL_CYCLE"])
    excluded = set(signature_genes) | signature.AXIS_GENES
    values_matrix = z.to_numpy(dtype=float)
    mean_bin = pd.qcut(values_matrix.mean(axis=1), 10, labels=False, duplicates="drop")
    variance_bin = pd.qcut(
        values_matrix.var(axis=1), 10, labels=False, duplicates="drop"
    )
    detection_bin = pd.qcut(
        (values_matrix > 0).mean(axis=1), 10, labels=False, duplicates="drop"
    )
    category = np.array(
        ["gc" if gene in gc_genes else "non_gc" for gene in z.index]
    )
    keys = np.array(
        [
            f"{category[i]}:{mean_bin[i]}:{variance_bin[i]}:{detection_bin[i]}"
            for i in range(len(z.index))
        ]
    )
    eligible = np.array([gene not in excluded for gene in z.index], dtype=bool)
    pools = {
        key: np.where(eligible & (keys == key))[0]
        for key in np.unique(keys[eligible])
    }
    by_category = {
        cat: np.where(eligible & (category == cat))[0]
        for cat in ("gc", "non_gc")
    }
    true_key = {
        gene: keys[z.index.get_loc(gene)]
        for gene in true_present
    }
    true_category = {
        gene: category[z.index.get_loc(gene)]
        for gene in true_present
    }
    rng = np.random.default_rng(seed)
    n_sets = permutations
    null_scores = np.zeros((n_sets, z.shape[1]), dtype=float)
    for permutation in range(n_sets):
        selected = np.empty(len(true_present), dtype=int)
        for position, gene in enumerate(true_present):
            pool = pools.get(true_key[gene], np.array([], dtype=int))
            if len(pool) < 5:
                pool = by_category[true_category[gene]]
            selected[position] = int(rng.choice(pool))
        null_scores[permutation] = values_matrix[selected].mean(axis=0)
    k = values["K_leave_signature_out"].to_numpy()
    k_centered = k - k.mean()
    scores_centered = null_scores - null_scores.mean(axis=1, keepdims=True)
    null_rhos = (scores_centered @ k_centered) / np.sqrt(
        np.sum(scores_centered**2, axis=1) * np.sum(k_centered**2)
    )
    true_rho = spearmanr(values["FOXM1_signature"], k).statistic
    return {
        "matched_null_mean_rho": float(np.mean(null_rhos)),
        "matched_null_sd_rho": float(np.std(null_rhos, ddof=1)),
        "matched_null_z": float(
            (true_rho - np.mean(null_rhos)) / np.std(null_rhos, ddof=1)
        ),
        "matched_null_empirical_p": float(
            (np.sum(null_rhos >= true_rho) + 1) / (len(null_rhos) + 1)
        ),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    signature_table = pd.read_csv(
        REGULATOR / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    )
    signature_genes = signature_table[
        signature_table["signature"].eq("FOXM1_activity_primary")
    ]["gene"].tolist()
    gene_sets = ars.read_gmt()

    rows = []
    tcga_expression = load_tcga()
    tcga = score_expression(tcga_expression, signature_genes, gene_sets)
    tcga_signature_available = sum(
        gene in tcga_expression.index.astype(str).str.upper()
        for gene in signature_genes
    )
    rho, p_value = spearmanr(tcga["FOXM1_signature"], tcga["K_leave_signature_out"])
    tcga_null = matched_signature_null(
        tcga_expression,
        tcga,
        gene_sets,
        signature_genes,
        seed=20261125,
    )
    rows.append(
        {
            "cohort": "TCGA-STAD",
            "design": "cross-sectional tumours",
            "n": len(tcga),
            "signature_genes_available": tcga_signature_available,
            "rho": rho,
            "p_value": p_value,
            **adjusted_partial(tcga, ["Epi"]),
            "partial_rho_global_adjusted": adjusted_partial(
                tcga, ["Global", "Epi"]
            )["partial_rho_adjusted"],
            "partial_p_global_adjusted": adjusted_partial(
                tcga, ["Global", "Epi"]
            )["partial_p_adjusted"],
            "partial_rho_proliferation_adjusted": adjusted_partial(
                tcga, ["E2F", "G2M", "MYC", "Epi"]
            )["partial_rho_adjusted"],
            "partial_p_proliferation_adjusted": adjusted_partial(
                tcga, ["E2F", "G2M", "MYC", "Epi"]
            )["partial_p_adjusted"],
            **tcga_null,
            "significance_role": (
                "partial-coverage sensitivity only; use full cBioPortal "
                "holdout for the primary signature analysis"
            ),
        }
    )
    tcga.to_csv(OUT / "TCGA_STAD_holdout_scores.tsv", sep="\t")

    expression, metadata = load_gse84437()
    gse84437 = score_expression(expression, signature_genes, gene_sets)
    gse84437_signature_available = sum(
        gene in expression.index.astype(str).str.upper()
        for gene in signature_genes
    )
    rho, p_value = spearmanr(
        gse84437["FOXM1_signature"], gse84437["K_leave_signature_out"]
    )
    gse84437_null = matched_signature_null(
        expression,
        gse84437,
        gene_sets,
        signature_genes,
        seed=20261126,
    )
    rows.append(
        {
            "cohort": "GSE84437",
            "design": "cross-sectional tumours",
            "n": len(gse84437),
            "signature_genes_available": gse84437_signature_available,
            "rho": rho,
            "p_value": p_value,
            **adjusted_partial(gse84437, ["Epi"]),
            "partial_rho_global_adjusted": adjusted_partial(
                gse84437, ["Global", "Epi"]
            )["partial_rho_adjusted"],
            "partial_p_global_adjusted": adjusted_partial(
                gse84437, ["Global", "Epi"]
            )["partial_p_adjusted"],
            "partial_rho_proliferation_adjusted": adjusted_partial(
                gse84437, ["E2F", "G2M", "MYC", "Epi"]
            )["partial_rho_adjusted"],
            "partial_p_proliferation_adjusted": adjusted_partial(
                gse84437, ["E2F", "G2M", "MYC", "Epi"]
            )["partial_p_adjusted"],
            **gse84437_null,
            "significance_role": "independent holdout for signature-K association; not outcome",
        }
    )
    gse84437.to_csv(OUT / "GSE84437_holdout_scores.tsv", sep="\t")

    expression, metadata = load_gse208099()
    gse208099 = score_expression(expression, signature_genes, gene_sets)
    titles = metadata["Sample_title"].astype(str)
    gse208099["group"] = np.where(
        titles.str.lower().str.contains("tumor"),
        "tumor",
        np.where(titles.str.lower().str.contains("normal"), "normal", ""),
    )
    title_parts = titles.str.extract(
        r"^\s*(\S+)\s+(tumor|adjacent\s+normal)\s+(\d+)\s*$",
        expand=True,
        flags=2,
    )
    gse208099["lesion_group"] = title_parts[0]
    gse208099["pair"] = (
        title_parts[0].fillna("") + "_" + title_parts[2].fillna("")
    )
    pair_rows = []
    for pair, group in gse208099.groupby("pair"):
        if set(group["group"]) != {"tumor", "normal"}:
            continue
        tumor = group[group["group"].eq("tumor")].iloc[0]
        normal = group[group["group"].eq("normal")].iloc[0]
        pair_rows.append(
            {
                "pair": pair,
                "delta_G": tumor["G"] - normal["G"],
                "delta_C": tumor["C"] - normal["C"],
                "delta_K": tumor["K_leave_signature_out"]
                - normal["K_leave_signature_out"],
                "delta_signature": tumor["FOXM1_signature"]
                - normal["FOXM1_signature"],
                "delta_Epi": tumor["Epi"] - normal["Epi"],
            }
        )
    pair_frame = pd.DataFrame(pair_rows)
    pair_frame.to_csv(
        OUT / "GSE208099_holdout_paired_deltas.tsv", sep="\t", index=False
    )
    for outcome in ["delta_G", "delta_C", "delta_K"]:
        design = sm.add_constant(pair_frame[["delta_Epi"]])
        model = sm.OLS(pair_frame[outcome], design).fit(cov_type="HC3")
        raw_test = wilcoxon(
            pair_frame[outcome],
            zero_method="wilcox",
            alternative="two-sided",
            method="exact",
        )
        rows.append(
            {
                "cohort": "GSE208099",
                "design": f"16 paired lesions: {outcome}",
                "n_pairs": len(pair_frame),
                "raw_mean_delta": pair_frame[outcome].mean(),
                "raw_median_delta": pair_frame[outcome].median(),
                "raw_wilcoxon_p": raw_test.pvalue,
                "epithelial_adjusted_intercept": model.params["const"],
                "ci_low": model.conf_int().loc["const", 0],
                "ci_high": model.conf_int().loc["const", 1],
                "p_value": model.pvalues["const"],
                "significance_role": "independent paired boundary cohort",
            }
        )
    tumor = gse208099[gse208099["group"].eq("tumor")].copy()
    tumor["is_SM"] = tumor["lesion_group"].eq("SM").astype(int)
    progression_rows = []
    for metric in [
        "FOXM1_signature",
        "G",
        "C",
        "K_leave_signature_out",
    ]:
        design = sm.add_constant(tumor[["is_SM", "Epi"]])
        model = sm.OLS(tumor[metric], design).fit(cov_type="HC3")
        m_values = tumor.loc[tumor["is_SM"].eq(0), metric]
        sm_values = tumor.loc[tumor["is_SM"].eq(1), metric]
        raw_test = mannwhitneyu(
            sm_values,
            m_values,
            alternative="two-sided",
            method="exact",
        )
        progression_rows.append(
            {
                "comparison": "SM_tumour_vs_M_tumour",
                "metric": metric,
                "n_M": len(m_values),
                "n_SM": len(sm_values),
                "M_mean": m_values.mean(),
                "SM_mean": sm_values.mean(),
                "raw_difference_SM_minus_M": sm_values.mean() - m_values.mean(),
                "mann_whitney_p": raw_test.pvalue,
                "epithelial_adjusted_difference": model.params["is_SM"],
                "adjusted_ci_low": model.conf_int().loc["is_SM", 0],
                "adjusted_ci_high": model.conf_int().loc["is_SM", 1],
                "adjusted_p": model.pvalues["is_SM"],
            }
        )
    progression = pd.DataFrame(progression_rows)
    progression["adjusted_FDR"] = multipletests(
        progression["adjusted_p"],
        method="fdr_bh",
    )[1]
    progression.to_csv(
        OUT / "GSE208099_M_vs_SM_tumour_transition.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(rows).to_csv(
        OUT / "independent_bulk_holdout_results.tsv", sep="\t", index=False
    )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
