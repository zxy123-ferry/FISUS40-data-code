from __future__ import annotations
import os

import gzip
import io
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from docx import Document
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings(
    "ignore",
    message="The design matrix is rank-deficient.*",
    category=Warning,
)
try:
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except Exception:
    pass


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/revision_v17_novelty_20261125"))
ADV = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
REG = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))
SOURCE = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1"))
OUT = ROOT / "analysis"
DATA = ROOT / "data"

sys.path[:0] = [
    str(ADV / "scripts"),
    str(REG),
    str(SOURCE / "scripts"),
]
import analysis_lib as ars  # noqa: E402
import independent_bulk_holdout as holdout  # noqa: E402


AXIS = ["FOXM1", "E2F1", "TFDP1", "LDHA", "PKM"]
PLASMA = ["MZB1", "JCHAIN", "DERL3", "SDC1", "TNFRSF17", "IGHG1", "IGKC", "XBP1"]
CHIEF = ["PGC", "GIF", "MUC6", "ATP4A", "ATP4B", "CHIA"]
B_CELL = ["MS4A1", "CD79A", "CD79B", "BANK1", "PAX5"]
T_CELL = ["CD3D", "CD3E", "CD2", "TRAC", "IL7R"]
MYELOID = ["LYZ", "CD68", "CD14", "C1QA", "C1QB", "AIF1"]
CAF = ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FN1", "ACTA2", "PDGFRB"]
ENDOTHELIAL = ["PECAM1", "VWF", "KDR", "EMCN"]
EPITHELIAL = ["EPCAM", "KRT7", "KRT8", "KRT18", "KRT19"]

UPR6_2020 = {
    "FKBP14": 0.267719774,
    "TUBB2A": 0.193233442,
    "SLC1A4": -0.246893982,
    "SEC11A": 0.484354542,
    "IFIT1": 0.152379968,
    "IGFBP1": 0.127045661,
}
ER8_2022 = {
    "PTTG1IP": 1.03e-3,
    "FBXO6": -3.03e-3,
    "ACKR3": 4.82e-3,
    "CDIP1": 2.68e-5,
    "SNAI2": 2.50e-10,
    "CYP1B1": 1.34e-3,
    "BHLHA15": 1.13e-10,
    "CREB3L3": 2.07e-3,
}
ERS9_2026 = [
    "IGFBP7",
    "CXCR4",
    "SPARC",
    "GADD45B",
    "NPC2",
    "LY96",
    "RGS1",
    "MGP",
    "THBS1",
]


def save_tsv(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(OUT / name, sep="\t", index=False)


def zscore_rows(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.apply(lambda row: row.fillna(row.median()), axis=1)
    return frame.sub(frame.mean(axis=1), axis=0).div(
        frame.std(axis=1).replace(0, np.nan), axis=0
    ).fillna(0)


def normalize_gene_index(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.index = frame.index.astype(str).str.upper()
    return frame.groupby(level=0).mean()


def mean_score(z: pd.DataFrame, genes: list[str]) -> pd.Series:
    present = [gene for gene in genes if gene in z.index]
    if not present:
        return pd.Series(np.nan, index=z.columns)
    return z.loc[present].mean(axis=0)


def weighted_score(z: pd.DataFrame, coefficients: dict[str, float]) -> pd.Series:
    present = {gene: coef for gene, coef in coefficients.items() if gene in z.index}
    if not present:
        return pd.Series(np.nan, index=z.columns)
    return sum(z.loc[gene] * coef for gene, coef in present.items())


def rank_score(z: pd.DataFrame, genes: list[str]) -> pd.Series:
    present = [gene for gene in genes if gene in z.index]
    if not present:
        return pd.Series(np.nan, index=z.columns)
    ranks = z.loc[present].rank(axis=1, pct=True)
    return ranks.mean(axis=0)


def parse_gencode_upr_289() -> list[str]:
    path = DATA / "BMC_2026_supp" / "12876_2026_5377_MOESM2_ESM.docx"
    doc = Document(path)
    if not doc.tables:
        return []
    return [
        row.cells[1].text.strip().upper()
        for row in doc.tables[0].rows[1:]
        if row.cells[1].text.strip()
    ]


def load_holdouts():
    outputs = {}

    expr_84437, _ = holdout.load_gse84437()
    expr_84437 = normalize_gene_index(expr_84437)
    scores_84437 = pd.read_csv(
        ADV / "analysis" / "GSE84437_FISUS40_samples.tsv",
        sep="\t",
        index_col=0,
    )
    common = scores_84437.index.intersection(expr_84437.columns)
    outputs["GSE84437"] = (
        expr_84437[common],
        scores_84437.loc[common],
    )

    expr_208099, _ = holdout.load_gse208099()
    expr_208099 = normalize_gene_index(expr_208099)
    scores_208099 = pd.read_csv(
        ADV / "analysis" / "GSE208099_FISUS40_samples.tsv",
        sep="\t",
        index_col=0,
    )
    common = scores_208099.index.intersection(expr_208099.columns)
    outputs["GSE208099"] = (
        expr_208099[common],
        scores_208099.loc[common],
    )

    tcga_required = DATA / "TCGA_STAD_required_novelty_expression.tsv.gz"
    if tcga_required.exists():
        expr_tcga = normalize_gene_index(
            pd.read_csv(tcga_required, sep="\t", index_col=0)
        )
    else:
        expr_tcga = normalize_gene_index(holdout.load_tcga())
    scores_tcga = pd.read_csv(
        ADV / "analysis" / "TCGA_STAD_FISUS40_samples.tsv",
        sep="\t",
        index_col=0,
    )
    common = scores_tcga.index.intersection(expr_tcga.columns)
    outputs["TCGA-STAD"] = (
        expr_tcga[common],
        scores_tcga.loc[common],
    )
    return outputs


def build_signature_frame(
    z: pd.DataFrame,
    fisus_genes: list[str],
    gene_sets: dict[str, list[str]],
    ers289: list[str],
) -> pd.DataFrame:
    present_ers289 = [gene for gene in ers289 if gene in z.index]
    signatures = {
        "FISUS40": mean_score(z, fisus_genes),
        "FISUS40_rank": rank_score(z, fisus_genes),
        "FISUS_no_SEC11A_TUBB2A": mean_score(
            z, [gene for gene in fisus_genes if gene not in {"SEC11A", "TUBB2A"}]
        ),
        "Protein_Secretion_full": mean_score(z, gene_sets["Protein Secretion"]),
        "UPR_full": mean_score(z, gene_sets["Unfolded Protein Response"]),
        "Secretory_UPR_209": mean_score(
            z,
            list(dict.fromkeys(
                gene_sets["Protein Secretion"]
                + gene_sets["Unfolded Protein Response"]
            )),
        ),
        "UPR6_2020": weighted_score(z, UPR6_2020),
        "ER8_2022": weighted_score(z, ER8_2022),
        "ERS9_2026": mean_score(z, ERS9_2026),
        "ERS289_2026": mean_score(z, present_ers289),
    }
    for size in [30, 50]:
        genes = pd.read_csv(
            ADV / "analysis" / f"FISUS{size}_frozen_genes.tsv",
            sep="\t",
        )["gene"].tolist()
        signatures[f"FISUS{size}"] = mean_score(z, genes)
    return pd.DataFrame(signatures, index=z.columns)


def cv_r2(y: np.ndarray, x: np.ndarray, repeats: int = 20, folds: int = 5) -> float:
    rng = np.random.default_rng(20261301)
    scores = []
    n = len(y)
    for _ in range(repeats):
        order = rng.permutation(n)
        pred = np.full(n, np.nan)
        for fold in np.array_split(order, folds):
            train = np.setdiff1d(order, fold)
            design = sm.add_constant(x[train], has_constant="add")
            model = sm.OLS(y[train], design).fit()
            pred[fold] = model.predict(sm.add_constant(x[fold], has_constant="add"))
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        scores.append(1 - ss_res / ss_tot)
    return float(np.mean(scores))


def nested_benchmark(frame: pd.DataFrame) -> pd.DataFrame:
    y = frame["K_FISUS40_residual"].to_numpy(float)
    competitors = [
        "Protein_Secretion_full",
        "UPR_full",
        "Secretory_UPR_209",
        "UPR6_2020",
        "ER8_2022",
        "ERS9_2026",
        "ERS289_2026",
    ]
    fisus = frame["FISUS40"].to_numpy(float)
    rows = []
    for competitor in competitors:
        alt = frame[competitor].to_numpy(float)
        if np.isnan(alt).all() or np.nanstd(alt) == 0:
            continue
        base_design = sm.add_constant(alt, has_constant="add")
        full_design = sm.add_constant(np.column_stack([alt, fisus]), has_constant="add")
        base = sm.OLS(y, base_design).fit()
        full = sm.OLS(y, full_design).fit()
        delta_r2 = float(full.rsquared - base.rsquared)
        partial_rho, partial_p = spearmanr(
            sm.OLS(fisus, base_design).fit().resid,
            sm.OLS(y, base_design).fit().resid,
        )
        rng = np.random.default_rng(20261302)
        boot = []
        for _ in range(2000):
            idx = rng.integers(0, len(y), len(y))
            rho_f = spearmanr(fisus[idx], y[idx]).statistic
            rho_c = spearmanr(alt[idx], y[idx]).statistic
            boot.append(rho_f - rho_c)
        boot = np.asarray(boot)
        rows.append(
            {
                "comparison": competitor,
                "n": len(y),
                "competitor_rho": spearmanr(alt, y).statistic,
                "fisus_rho": spearmanr(fisus, y).statistic,
                "partial_rho_fisus_over_competitor": partial_rho,
                "partial_p": partial_p,
                "delta_r2": delta_r2,
                "delta_aic_competitor_minus_full": float(base.aic - full.aic),
                "delta_bic_competitor_minus_full": float(base.bic - full.bic),
                "rho_difference": spearmanr(fisus, y).statistic
                - spearmanr(alt, y).statistic,
                "rho_difference_ci_low": float(np.quantile(boot, 0.025)),
                "rho_difference_ci_high": float(np.quantile(boot, 0.975)),
                "bootstrap_p_difference": float(
                    2 * min((boot <= 0).mean(), (boot >= 0).mean())
                ),
                "cv_r2_competitor": cv_r2(y, alt[:, None]),
                "cv_r2_competitor_plus_fisus": cv_r2(
                    y, np.column_stack([alt, fisus])
                ),
            }
        )
    return pd.DataFrame(rows)


def leave_one_gene(frame: pd.DataFrame, z: pd.DataFrame, fisus_genes: list[str]):
    y = frame["K_FISUS40_residual"].to_numpy(float)
    baseline_rho = spearmanr(frame["FISUS40"], y).statistic
    rows = []
    for gene in fisus_genes:
        if gene not in z.index:
            rows.append(
                {
                    "removed_gene": gene,
                    "genes_retained": None,
                    "rho": np.nan,
                    "p": np.nan,
                    "delta_rho_vs_FISUS40": np.nan,
                    "note": "gene_not_measured",
                }
            )
            continue
        present = [g for g in fisus_genes if g in z.index and g != gene]
        score = mean_score(z, present)
        if score.nunique(dropna=True) < 2:
            rho, p = np.nan, np.nan
            note = "constant_score"
        else:
            rho, p = spearmanr(score, y)
            note = ""
        rows.append(
            {
                "removed_gene": gene,
                "genes_retained": len(present),
                "rho": rho,
                "p": p,
                "delta_rho_vs_FISUS40": rho - baseline_rho,
                "note": note,
            }
        )
    return pd.DataFrame(rows)


def matched_null(
    z: pd.DataFrame,
    frame: pd.DataFrame,
    gene_sets: dict[str, list[str]],
    fisus_genes: list[str],
    permutations: int = 2000,
    seed: int = 20261303,
) -> dict[str, float]:
    y = frame["K_FISUS40_residual"].to_numpy(float)
    true_genes = [gene for gene in fisus_genes if gene in z.index]
    true_rho = spearmanr(frame["FISUS40"], y).statistic
    excluded = (
        set(fisus_genes)
        | set(AXIS)
        | set(gene_sets["Glycolysis"])
        | set(gene_sets["CELL_CYCLE"])
        | set(gene_sets["E2F Targets"])
        | set(gene_sets["Myc Targets V1"])
        | set(gene_sets["Myc Targets V2"])
    )
    pools = {
        "Protein Secretion": [
            g for g in gene_sets["Protein Secretion"]
            if g in z.index and g not in excluded
        ],
        "UPR": [
            g for g in gene_sets["Unfolded Protein Response"]
            if g in z.index and g not in excluded
        ],
    }
    matrix = z.to_numpy(float)
    mean_bin = pd.qcut(matrix.mean(axis=1), 10, labels=False, duplicates="drop")
    var_bin = pd.qcut(matrix.var(axis=1), 10, labels=False, duplicates="drop")
    det_bin = pd.qcut((matrix > 0).mean(axis=1), 10, labels=False, duplicates="drop")
    keys = pd.Series(
        [f"{m}:{v}:{d}" for m, v, d in zip(mean_bin, var_bin, det_bin)],
        index=z.index,
    )
    by_program = {
        "Protein Secretion": set(gene_sets["Protein Secretion"]),
        "UPR": set(gene_sets["Unfolded Protein Response"]),
    }
    true_program = {
        gene: ("Protein Secretion" if gene in by_program["Protein Secretion"] else "UPR")
        for gene in true_genes
    }
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(permutations):
        selected = []
        for gene in true_genes:
            program = true_program[gene]
            pool = [
                candidate for candidate in pools[program]
                if keys.loc[candidate] == keys.loc[gene]
                and candidate not in selected
            ]
            if len(pool) < 5:
                pool = [candidate for candidate in pools[program] if candidate not in selected]
            selected.append(str(rng.choice(pool)))
        score = z.loc[selected].mean(axis=0)
        null.append(spearmanr(score, y).statistic)
    null = np.asarray(null, dtype=float)
    return {
        "matched_true_rho": true_rho,
        "matched_null_mean": float(null.mean()),
        "matched_null_sd": float(null.std(ddof=1)),
        "matched_null_z": float((true_rho - null.mean()) / null.std(ddof=1)),
        "matched_null_empirical_p": float(
            (np.sum(null >= true_rho) + 1) / (permutations + 1)
        ),
        "matched_null_permutations": permutations,
    }


def cell_adjustment(
    cohort: str,
    expression: pd.DataFrame,
    frame: pd.DataFrame,
    gene_sets: dict[str, list[str]],
    fisus_genes: list[str],
) -> list[dict[str, object]]:
    z = zscore_rows(expression)
    states = {
        "plasma": PLASMA,
        "chief": CHIEF,
        "B_cell": B_CELL,
        "T_cell": T_CELL,
        "myeloid": MYELOID,
        "CAF": CAF,
        "endothelial": ENDOTHELIAL,
        "epithelial": EPITHELIAL,
    }
    state_scores = pd.DataFrame(index=z.columns)
    for state, genes in states.items():
        present = [gene for gene in genes if gene in z.index]
        if len(present) >= 2:
            values = z.loc[present].mean(axis=0)
            if values.notna().any() and values.nunique(dropna=True) > 1:
                state_scores[f"cell_{state}"] = values
    fisus = frame["FISUS40"].reindex(z.columns)
    base = frame.reindex(z.columns)
    covariates = base[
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
    ].astype(float)
    y_original = base["K_leave_signature_out"].astype(float)
    rows = []
    for adjustment_name, cols in {
        "none": [],
        "plasma": ["plasma"],
        "chief": ["chief"],
        "plasma_plus_chief": ["plasma", "chief"],
        "full_cell_markers": [
            "plasma",
            "chief",
            "B_cell",
            "T_cell",
            "myeloid",
            "CAF",
            "endothelial",
            "epithelial",
        ],
    }.items():
        cols = [
            f"cell_{column}"
            for column in cols
            if f"cell_{column}" in state_scores.columns
        ]
        design = sm.add_constant(
            pd.concat([covariates, state_scores[cols]], axis=1),
            has_constant="add",
        )
        complete = design.notna().all(axis=1) & y_original.notna() & fisus.notna()
        design = design.loc[complete]
        y_fit = y_original.loc[complete]
        fisus_fit = fisus.loc[complete]
        residual = sm.OLS(y_fit, design).fit().resid
        rho, p = spearmanr(fisus_fit, residual)
        rows.append(
            {
                "cohort": cohort,
                "adjustment": adjustment_name,
                "n": int(complete.sum()),
                "included_state_scores": (
                    "+".join(column.removeprefix("cell_") for column in cols)
                    if cols
                    else "none"
                ),
                "partial_rho": rho,
                "p": p,
            }
        )
    return rows


def load_gse75243() -> tuple[pd.DataFrame, pd.Series]:
    path = DATA / "GEO_perturbations" / "GSE75243" / "GSE75243_series_matrix.txt.gz"
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    start = text.index("!series_matrix_table_begin") + len(
        "!series_matrix_table_begin"
    )
    end = text.index("!series_matrix_table_end")
    matrix = pd.read_csv(io.StringIO(text[start:end]), sep="\t")
    mapping = pd.read_csv(
        Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/dataset_expansion_20261121"))
        / "round5"
        / "platforms"
        / "GPL5175_symbol_mapping.tsv",
        sep="\t",
    )
    matrix = matrix.merge(mapping, left_on="ID_REF", right_on="probe_id", how="inner")
    values = matrix.drop(columns=["ID_REF", "probe_id", "symbol"])
    values.index = matrix["symbol"].astype(str).str.upper()
    values = values.apply(pd.to_numeric, errors="coerce")
    values = values.groupby(level=0).mean()
    group = pd.Series(
        {
            "GSM1946797": "FOXM1_KD",
            "GSM1946798": "FOXM1_KD",
            "GSM1946799": "SCR",
            "GSM1946800": "SCR",
        }
    )
    return values, group


def perturbation_replication(
    gene_sets: dict[str, list[str]],
    fisus_genes: list[str],
    foxm1_genes: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    expression, group = load_gse75243()
    z = zscore_rows(expression)
    frame = pd.DataFrame(index=z.columns)
    frame["FISUS40"] = mean_score(z, fisus_genes)
    frame["FOXM1_axis"] = mean_score(z, AXIS)
    frame["TF_arm"] = mean_score(z, ["FOXM1", "E2F1", "TFDP1"])
    frame["metabolic_arm"] = mean_score(z, ["LDHA", "PKM"])
    frame["BDI"] = frame["TF_arm"] - frame["metabolic_arm"]
    frame["G"] = mean_score(z, gene_sets["Glycolysis"])
    frame["C"] = mean_score(z, gene_sets["CELL_CYCLE"])
    frame["K"] = np.minimum(frame["G"], frame["C"])
    frame["FOXM1_signature"] = mean_score(z, foxm1_genes)
    frame["group"] = group.reindex(frame.index)
    rows = []
    for metric in ["FISUS40", "TF_arm", "metabolic_arm", "BDI", "FOXM1_axis"]:
        kd = frame.loc[frame["group"].eq("FOXM1_KD"), metric].to_numpy(float)
        ctl = frame.loc[frame["group"].eq("SCR"), metric].to_numpy(float)
        diff = kd.mean() - ctl.mean()
        rows.append(
            {
                "metric": metric,
                "n_KD": len(kd),
                "n_control": len(ctl),
                "KD_mean": kd.mean(),
                "control_mean": ctl.mean(),
                "difference": diff,
                "direction": "up" if diff > 0 else "down",
            }
        )
    return frame.reset_index(names="sample"), pd.DataFrame(rows)


def codirection_summary() -> pd.DataFrame:
    path = (
        Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))
        / "coprimary_analysis"
        / "paired_G_C_codirection_tests.tsv"
    )
    source = pd.read_csv(path, sep="\t")
    fisher = np.arctanh(source["spearman_delta_G_delta_C"].clip(-0.999, 0.999))
    weights = source["n_pairs"] - 3
    pooled_z = float(np.sum(fisher * weights) / np.sum(weights))
    pooled_rho = float(np.tanh(pooled_z))
    se = float(np.sqrt(1 / np.sum(weights)))
    zcrit = 1.959963984540054
    rows = []
    for _, row in source.iterrows():
        rows.append(
            {
                "cohort": row["cohort"],
                "n_pairs": int(row["n_pairs"]),
                "both_higher_fraction": float(row["both_higher_fraction"]),
                "both_higher_count": int(row["both_higher_count"]),
                "rho_delta_G_delta_C": float(row["spearman_delta_G_delta_C"]),
                "p": float(row["spearman_p"]),
                "comparison": "cohort",
            }
        )
    rows.append(
        {
            "cohort": "pooled_Fisher_z",
            "n_pairs": int(source["n_pairs"].sum()),
            "both_higher_fraction": float(
                source["both_higher_count"].sum() / source["n_pairs"].sum()
            ),
            "both_higher_count": int(source["both_higher_count"].sum()),
            "rho_delta_G_delta_C": pooled_rho,
            "p": float(2 * (1 - 0.5 * (1 + math.erf(abs(pooled_z / se) / math.sqrt(2))))),
            "comparison": "pooled_Fisher_z",
        }
    )
    return pd.DataFrame(rows)


def bivariate_structure() -> pd.DataFrame:
    path = (
        Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))
        / "coprimary_analysis"
        / "paired_G_C_K_samples.tsv"
    )
    frame = pd.read_csv(path, sep="\t")
    centered = frame.groupby("cohort")[["delta_G_z", "delta_C_z"]].transform(
        lambda values: values - values.mean()
    )
    covariance = centered.cov()
    correlation = centered.corr()
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    loadings = eigenvectors[:, 0]
    if loadings.sum() < 0:
        loadings = -loadings
    return pd.DataFrame(
        [
            {
                "n_pairs": len(frame),
                "var_delta_G": covariance.loc["delta_G_z", "delta_G_z"],
                "var_delta_C": covariance.loc["delta_C_z", "delta_C_z"],
                "covariance": covariance.loc["delta_G_z", "delta_C_z"],
                "correlation": correlation.loc["delta_G_z", "delta_C_z"],
                "PC1_variance_fraction": eigenvalues[0] / eigenvalues.sum(),
                "PC1_loading_G": loadings[0],
                "PC1_loading_C": loadings[1],
                "shared_covariance_fraction_of_total_gc_variance": (
                    2 * covariance.loc["delta_G_z", "delta_C_z"]
                    / (
                        covariance.loc["delta_G_z", "delta_G_z"]
                        + covariance.loc["delta_C_z", "delta_C_z"]
                        + 2 * covariance.loc["delta_G_z", "delta_C_z"]
                    )
                ),
            }
        ]
    )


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
    foxm1_genes = signature_table[
        signature_table["signature"].eq("FOXM1_activity_primary")
    ]["gene"].tolist()
    ers289 = parse_gencode_upr_289()

    signature_definition_rows = []
    for name, genes, source in [
        ("FISUS40", fisus_genes, "current study"),
        ("UPR6_2020", list(UPR6_2020), "10.21203/rs.3.rs-41161/v1"),
        ("ER8_2022", list(ER8_2022), "10.3389/fgene.2022.944105"),
        ("ERS9_2026", ERS9_2026, "10.1186/s12876-026-05377-1"),
        ("ERS289_2026", ers289, "10.1186/s12876-026-05377-1"),
    ]:
        for gene in genes:
            signature_definition_rows.append(
                {"signature": name, "gene": gene.upper(), "source": source}
            )
    save_tsv(
        pd.DataFrame(signature_definition_rows),
        "novelty_signature_definitions.tsv",
    )

    holdouts = load_holdouts()
    all_benchmark = []
    all_leave_one = []
    all_matched = []
    all_cell_adjust = []
    calibration_rows = []

    for cohort, (expression, base) in holdouts.items():
        z = zscore_rows(expression)
        signatures = build_signature_frame(
            z, fisus_genes, gene_sets, ers289
        )
        frame = base.join(
            signatures.drop(
                columns=[column for column in signatures.columns if column in base.columns]
            ),
            how="inner",
        )
        z = z.reindex(columns=frame.index)
        frame.to_csv(OUT / f"{cohort}_novelty_scores.tsv", sep="\t")
        benchmark = nested_benchmark(frame)
        benchmark.insert(0, "cohort", cohort)
        all_benchmark.append(benchmark)
        leave = leave_one_gene(frame, z, fisus_genes)
        leave.insert(0, "cohort", cohort)
        all_leave_one.append(leave)
        all_matched.append(
            {"cohort": cohort, **matched_null(z, frame, gene_sets, fisus_genes)}
        )
        all_cell_adjust.extend(
            cell_adjustment(
                cohort, expression, frame, gene_sets, fisus_genes
            )
        )

        # Fixed-reference score using GSE84437 as the reference.
        if cohort == "GSE84437":
            reference_mean = {}
            reference_sd = {}
            for gene in fisus_genes:
                if gene in expression.index:
                    reference_mean[gene] = float(expression.loc[gene].mean())
                    reference_sd[gene] = float(expression.loc[gene].std(ddof=0))
            with (OUT / "FISUS40_reference_scaling.json").open(
                "w", encoding="utf-8"
            ) as handle:
                json.dump(
                    {"mean": reference_mean, "sd": reference_sd},
                    handle,
                    indent=2,
                )
        elif (OUT / "FISUS40_reference_scaling.json").exists():
            scaling = json.loads(
                (OUT / "FISUS40_reference_scaling.json").read_text(
                    encoding="utf-8"
                )
            )
            fixed_values = {}
            for gene, mean in scaling["mean"].items():
                sd = scaling["sd"].get(gene, np.nan)
                if gene in expression.index and sd and np.isfinite(sd):
                    fixed_values[gene] = (expression.loc[gene] - mean) / sd
            if fixed_values:
                fixed_score = pd.concat(fixed_values, axis=1).mean(axis=1)
                rho_fixed, p_fixed = spearmanr(
                    fixed_score, frame["K_FISUS40_residual"]
                )
            else:
                rho_fixed, p_fixed = np.nan, np.nan
            rho_rank, p_rank = spearmanr(
                frame["FISUS40_rank"], frame["K_FISUS40_residual"]
            )
            calibration_rows.append(
                {
                    "cohort": cohort,
                    "fixed_reference_rho": rho_fixed,
                    "fixed_reference_p": p_fixed,
                    "rank_score_rho": rho_rank,
                    "rank_score_p": p_rank,
                    "cohort_z_rho": spearmanr(
                        frame["FISUS40"], frame["K_FISUS40_residual"]
                    ).statistic,
                }
            )

    save_tsv(pd.concat(all_benchmark, ignore_index=True), "head_to_head_benchmarks.tsv")
    save_tsv(pd.concat(all_leave_one, ignore_index=True), "leave_one_gene_sensitivity.tsv")
    save_tsv(pd.DataFrame(all_matched), "expression_matched_nulls.tsv")
    save_tsv(pd.DataFrame(all_cell_adjust), "cell_compartment_adjustment.tsv")
    save_tsv(pd.DataFrame(calibration_rows), "score_portability.tsv")

    codirection = codirection_summary()
    save_tsv(codirection, "G_C_codirection_summary.tsv")
    save_tsv(bivariate_structure(), "G_C_bivariate_structure.tsv")

    pert_samples, pert_contrasts = perturbation_replication(
        gene_sets, fisus_genes, foxm1_genes
    )
    save_tsv(pert_samples, "GSE75243_FOXM1_KD_scores.tsv")
    save_tsv(pert_contrasts, "GSE75243_FOXM1_KD_contrasts.tsv")

    summary = {
        "fisus_genes": len(fisus_genes),
        "ers289_genes_parsed": len(ers289),
        "holdouts": list(holdouts),
        "head_to_head_rows": int(sum(len(x) for x in all_benchmark)),
        "leave_one_gene_rows": int(sum(len(x) for x in all_leave_one)),
        "matched_null_rows": len(all_matched),
        "cell_adjustment_rows": len(all_cell_adjust),
    }
    (OUT / "novelty_bulk_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
