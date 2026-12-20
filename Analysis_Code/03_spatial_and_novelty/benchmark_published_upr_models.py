from __future__ import annotations
import os

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import f as f_dist
from scipy.stats import norm, spearmanr


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/revision_v17_novelty_20261125"))
sys.path.insert(0, str(ROOT / "scripts"))

import novelty_bulk_analysis as base  # noqa: E402


OUT = ROOT / "analysis"
FIG = ROOT / "figures"
SEED = 20261326


# Published UPR score formula:
# URPs = 0.2082 EIF4E + 0.0556 EXOSC1 - 0.1725 IARS1 - 0.4039 IGFBP1
#        + 0.0814 SPCS1 + 0.1412 TSPYL2 + 0.0951 TUBB2A
OUYANG7_2024 = {
    "EIF4E": 0.2082,
    "EXOSC1": 0.0556,
    "IARS1": -0.1725,
    "IGFBP1": -0.4039,
    "SPCS1": 0.0814,
    "TSPYL2": 0.1412,
    "TUBB2A": 0.0951,
}

# The NOX5 2026 article reports the 14-gene model and its Cox coefficients in
# Figure 4H, but does not distribute a machine-readable coefficient table.
# These coefficients were digitized from the figure. A sign-only proxy is
# tested separately as a sensitivity analysis.
NOX514_2026_DIGITIZED = {
    "NOX5": 0.95,
    "UMOD": 0.59,
    "GABARAPL2": 0.59,
    "CYP19A1": 0.44,
    "VWF": 0.41,
    "BFAR": 0.33,
    "NOX4": 0.28,
    "PROC": 0.24,
    "F5": 0.08,
    "BMP4": -0.21,
    "PEX5": -0.32,
    "SEC16A": -0.43,
    "DNAJB2": -0.53,
    "CFP": -1.13,
}

GENE_ALIASES = {
    "IARS1": ["IARS1", "IARS"],
}


def zscore_series(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    sd = values.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.nan, index=values.index)
    return (values - values.mean()) / sd


def resolve_gene(z: pd.DataFrame, gene: str) -> str | None:
    for candidate in GENE_ALIASES.get(gene, [gene]):
        if candidate in z.index:
            return candidate
    return None


def weighted_score_resolved(
    z: pd.DataFrame,
    weights: dict[str, float],
) -> tuple[pd.Series, dict[str, str]]:
    resolved = {}
    for gene in weights:
        found = resolve_gene(z, gene)
        if found:
            resolved[gene] = found
    score = sum(z.loc[found] * weights[gene] for gene, found in resolved.items())
    return score, resolved


def rank_score_resolved(
    z: pd.DataFrame,
    genes: list[str],
) -> tuple[pd.Series, dict[str, str]]:
    resolved = {}
    for gene in genes:
        found = resolve_gene(z, gene)
        if found:
            resolved[gene] = found
    ranks = z.loc[list(resolved.values())].rank(axis=1, pct=True)
    return ranks.mean(axis=0), resolved


def partial_r_from_fit(fit, term: str | int) -> tuple[float, float]:
    values = fit.tvalues
    t_value = float(values[term])
    df_resid = int(fit.df_resid)
    partial_r = float(np.sign(t_value) * np.sqrt(t_value**2 / (t_value**2 + df_resid)))
    p_value = float(2 * norm.sf(abs(t_value)))
    return partial_r, p_value


def nested_compare(
    frame: pd.DataFrame,
    competitor: str,
    fisus: str = "FISUS40",
) -> dict[str, object]:
    y = zscore_series(frame["K_FISUS40_residual"])
    xc = zscore_series(frame[competitor])
    xf = zscore_series(frame[fisus])
    complete = y.notna() & xc.notna() & xf.notna()
    y = y.loc[complete]
    xc = xc.loc[complete]
    xf = xf.loc[complete]

    base_fit = sm.OLS(y, sm.add_constant(xc, has_constant="add")).fit()
    full_fit = sm.OLS(
        y, sm.add_constant(pd.concat([xc, xf], axis=1), has_constant="add")
    ).fit()
    partial_rho, partial_p = partial_r_from_fit(full_fit, fisus)

    residual_rho, residual_p = spearmanr(
        sm.OLS(xf, sm.add_constant(xc, has_constant="add")).fit().resid,
        sm.OLS(y, sm.add_constant(xc, has_constant="add")).fit().resid,
    )
    rho_competitor, p_competitor = spearmanr(xc, y)
    rho_fisus, p_fisus = spearmanr(xf, y)

    cv_base, cv_full = base.cv_r2(y.to_numpy(), xc.to_numpy()[:, None]), None
    cv_full = base.cv_r2(y.to_numpy(), np.column_stack([xc, xf]))
    df_diff = int(full_fit.df_model - base_fit.df_model)
    lr_stat = float(2 * (full_fit.llf - base_fit.llf))
    lr_p = float(f_dist.sf(lr_stat / df_diff, df_diff, full_fit.df_resid))

    coef = float(full_fit.params[fisus])
    se = float(full_fit.bse[fisus])
    return {
        "n": int(complete.sum()),
        "competitor_rho": float(rho_competitor),
        "competitor_p": float(p_competitor),
        "fisus_rho": float(rho_fisus),
        "fisus_p": float(p_fisus),
        "partial_rho_fisus_over_competitor": float(partial_rho),
        "partial_rho_spearman_residual": float(residual_rho),
        "partial_rho_spearman_p": float(residual_p),
        "partial_coefficient": coef,
        "partial_coefficient_se": se,
        "partial_coefficient_ci_low": float(coef - 1.959963984540054 * se),
        "partial_coefficient_ci_high": float(coef + 1.959963984540054 * se),
        "partial_p": float(partial_p),
        "r2_competitor": float(base_fit.rsquared),
        "r2_competitor_plus_fisus": float(full_fit.rsquared),
        "delta_r2": float(full_fit.rsquared - base_fit.rsquared),
        "cv_r2_competitor": float(cv_base),
        "cv_r2_competitor_plus_fisus": float(cv_full),
        "cv_delta_r2": float(cv_full - cv_base),
        "aic_competitor": float(base_fit.aic),
        "aic_full": float(full_fit.aic),
        "delta_aic_full_minus_competitor": float(full_fit.aic - base_fit.aic),
        "delta_aic_competitor_minus_full": float(base_fit.aic - full_fit.aic),
        "bic_competitor": float(base_fit.bic),
        "bic_full": float(full_fit.bic),
        "delta_bic_full_minus_competitor": float(full_fit.bic - base_fit.bic),
        "delta_bic_competitor_minus_full": float(base_fit.bic - full_fit.bic),
        "likelihood_ratio_chi2": lr_stat,
        "likelihood_ratio_p": lr_p,
    }


def center_within_cohort(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    centered = frame.copy()
    for column in columns:
        centered[column] = centered.groupby("cohort")[column].transform(
            lambda values: (values - values.mean()) / values.std(ddof=0)
        )
    return centered


def meta_compare(frame: pd.DataFrame, competitor: str) -> dict[str, object]:
    cols = ["K_FISUS40_residual", competitor, "FISUS40"]
    centered = center_within_cohort(frame, cols)
    centered = centered.dropna(subset=cols)
    cohort_dummies = pd.get_dummies(centered["cohort"], drop_first=True, dtype=float)
    xc = centered[competitor].to_numpy(float)
    xf = centered["FISUS40"].to_numpy(float)
    y = centered["K_FISUS40_residual"].to_numpy(float)

    base_design = sm.add_constant(
        np.column_stack([xc, cohort_dummies.to_numpy(float)]),
        has_constant="add",
    )
    full_design = sm.add_constant(
        np.column_stack([xc, xf, cohort_dummies.to_numpy(float)]),
        has_constant="add",
    )
    base_fit = sm.OLS(y, base_design).fit()
    full_fit = sm.OLS(y, full_design).fit()
    partial_r, partial_p = partial_r_from_fit(full_fit, 2)
    return {
        "n": int(len(centered)),
        "cohorts": int(centered["cohort"].nunique()),
        "partial_rho_fisus_over_competitor": partial_r,
        "partial_p": partial_p,
        "r2_competitor": float(base_fit.rsquared),
        "r2_competitor_plus_fisus": float(full_fit.rsquared),
        "delta_r2": float(full_fit.rsquared - base_fit.rsquared),
        "aic_competitor": float(base_fit.aic),
        "aic_full": float(full_fit.aic),
        "delta_aic_full_minus_competitor": float(full_fit.aic - base_fit.aic),
        "delta_aic_competitor_minus_full": float(base_fit.aic - full_fit.aic),
        "bic_competitor": float(base_fit.bic),
        "bic_full": float(full_fit.bic),
        "delta_bic_full_minus_competitor": float(full_fit.bic - base_fit.bic),
        "delta_bic_competitor_minus_full": float(base_fit.bic - full_fit.bic),
    }


def grouped_cohort_cv(
    frame: pd.DataFrame,
    competitor: str,
) -> tuple[dict[str, float], pd.DataFrame]:
    cols = ["K_FISUS40_residual", competitor, "FISUS40"]
    centered = center_within_cohort(frame, cols).dropna(subset=cols)
    y = centered["K_FISUS40_residual"].to_numpy(float)
    xc = centered[competitor].to_numpy(float)
    xf = centered["FISUS40"].to_numpy(float)

    pred_base = np.full(len(centered), np.nan)
    pred_full = np.full(len(centered), np.nan)
    fold_rows = []
    for held_out in sorted(centered["cohort"].unique()):
        test = centered["cohort"].eq(held_out).to_numpy()
        train = ~test
        base_fit = sm.OLS(y[train], xc[train, None]).fit()
        full_fit = sm.OLS(y[train], np.column_stack([xc[train], xf[train]])).fit()
        pred_base[test] = base_fit.predict(xc[test, None])
        pred_full[test] = full_fit.predict(np.column_stack([xc[test], xf[test]]))
        fold_rows.append(
            {
                "held_out_cohort": held_out,
                "n_test": int(test.sum()),
                "q2_competitor": float(
                    1
                    - np.sum((y[test] - pred_base[test]) ** 2)
                    / np.sum(y[test] ** 2)
                ),
                "q2_competitor_plus_fisus": float(
                    1
                    - np.sum((y[test] - pred_full[test]) ** 2)
                    / np.sum(y[test] ** 2)
                ),
            }
        )
    fold_frame = pd.DataFrame(fold_rows)
    fold_frame["delta_q2"] = (
        fold_frame["q2_competitor_plus_fisus"] - fold_frame["q2_competitor"]
    )
    total_ss = float(np.sum(y**2))
    q2_base = float(1 - np.sum((y - pred_base) ** 2) / total_ss)
    q2_full = float(1 - np.sum((y - pred_full) ** 2) / total_ss)
    return {
        "grouped_cv_q2_competitor": q2_base,
        "grouped_cv_q2_competitor_plus_fisus": q2_full,
        "grouped_cv_delta_q2": q2_full - q2_base,
    }, fold_frame


def leave_one_cohort(meta_frame: pd.DataFrame, comparator: str) -> pd.DataFrame:
    rows = []
    cohorts = sorted(meta_frame["cohort"].unique())
    for excluded in cohorts:
        result = meta_compare(
            meta_frame[meta_frame["cohort"].ne(excluded)].copy(),
            comparator,
        )
        result.update({"excluded_cohort": excluded, "comparison": comparator})
        rows.append(result)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    holdouts = base.load_holdouts()
    fisus_genes = pd.read_csv(
        base.ADV / "analysis" / "FISUS40_frozen_genes.tsv",
        sep="\t",
    )["gene"].tolist()

    # The compact TCGA novelty file contains only FISUS40-related genes. Add
    # the published comparator genes fetched from the same cBioPortal profile.
    expr_tcga = base.normalize_gene_index(
        pd.read_csv(
            ROOT / "data" / "TCGA_STAD_required_novelty_expression.tsv.gz",
            sep="\t",
            index_col=0,
        )
    )
    expr_tcga_comparators = base.normalize_gene_index(
        pd.read_csv(
            ROOT / "data" / "TCGA_STAD_upr_comparator_expression.tsv.gz",
            sep="\t",
            index_col=0,
        )
    )
    expr_tcga = pd.concat([expr_tcga, expr_tcga_comparators])
    expr_tcga = expr_tcga.groupby(level=0).mean()
    scores_tcga = pd.read_csv(
        base.ADV / "analysis" / "TCGA_STAD_FISUS40_samples.tsv",
        sep="\t",
        index_col=0,
    )
    common_tcga = scores_tcga.index.intersection(expr_tcga.columns)
    holdouts["TCGA-STAD"] = (
        expr_tcga[common_tcga],
        scores_tcga.loc[common_tcga],
    )

    score_frames = []
    coverage_rows = []

    for cohort, (expression, base_frame) in holdouts.items():
        z = base.zscore_rows(expression)
        base_frame = pd.read_csv(
            OUT / f"{cohort}_novelty_scores.tsv",
            sep="\t",
            index_col=0,
        )
        for model_name, weights in [
            ("Ouyang7_2024", OUYANG7_2024),
            ("NOX514_2026", NOX514_2026_DIGITIZED),
        ]:
            resolved = {
                gene: resolve_gene(z, gene)
                for gene in weights
            }
            missing = sorted(gene for gene, found in resolved.items() if not found)
            coverage_rows.append(
                {
                    "cohort": cohort,
                    "model": model_name,
                    "n_genes_expected": len(weights),
                    "n_genes_available": len(weights) - len(missing),
                    "missing_genes": ";".join(missing),
                    "resolved_aliases": ";".join(
                        f"{gene}={found}"
                        for gene, found in resolved.items()
                        if found and found != gene
                    ),
                }
            )
            if missing:
                raise ValueError(
                    f"{cohort} is missing genes for {model_name}: {missing}"
                )

        signatures = pd.DataFrame(index=z.columns)
        signatures["Ouyang7_2024"], _ = weighted_score_resolved(z, OUYANG7_2024)
        signatures["NOX514_2026"], _ = weighted_score_resolved(
            z, NOX514_2026_DIGITIZED
        )
        signatures["NOX514_2026_sign"], _ = weighted_score_resolved(
            z,
            {
                gene: np.sign(weight)
                for gene, weight in NOX514_2026_DIGITIZED.items()
            },
        )
        signatures["Ouyang7_2024_rank"], _ = rank_score_resolved(
            z, list(OUYANG7_2024)
        )
        signatures["NOX514_2026_rank"], _ = rank_score_resolved(
            z, list(NOX514_2026_DIGITIZED)
        )
        signatures["FISUS40_rank_computed"], _ = rank_score_resolved(
            z, fisus_genes
        )

        frame = base_frame.join(signatures, how="inner")
        frame.insert(0, "cohort", cohort)
        score_frames.append(frame.reset_index(names="sample"))

    all_scores = pd.concat(score_frames, ignore_index=True)
    all_scores.to_csv(
        OUT / "published_upr_head_to_head_scores.tsv",
        sep="\t",
        index=False,
    )

    primary_rows = []
    sensitivity_rows = []
    comparisons = [
        ("Ouyang7_2024", "FISUS40"),
        ("NOX514_2026", "FISUS40"),
    ]
    sensitivities = [
        ("Ouyang7_2024_rank", "FISUS40_rank_computed"),
        ("NOX514_2026_sign", "FISUS40"),
        ("NOX514_2026_rank", "FISUS40_rank_computed"),
        ("Ouyang7_2024", "FISUS_no_SEC11A_TUBB2A"),
    ]
    for cohort, frame in all_scores.groupby("cohort", sort=False):
        for competitor, fisus in comparisons:
            result = nested_compare(frame, competitor, fisus)
            result.update(
                {
                    "cohort": cohort,
                    "comparison": competitor,
                    "fisus": fisus,
                }
            )
            primary_rows.append(result)
        for competitor, fisus in sensitivities:
            result = nested_compare(frame, competitor, fisus)
            result.update(
                {
                    "cohort": cohort,
                    "comparison": competitor,
                    "fisus": fisus,
                }
            )
            sensitivity_rows.append(result)

    primary = pd.DataFrame(primary_rows)
    primary = primary[
        [
            "cohort",
            "comparison",
            "fisus",
            "n",
            "competitor_rho",
            "fisus_rho",
            "partial_rho_fisus_over_competitor",
            "partial_rho_spearman_residual",
            "partial_p",
            "r2_competitor",
            "r2_competitor_plus_fisus",
            "delta_r2",
            "cv_r2_competitor",
            "cv_r2_competitor_plus_fisus",
            "cv_delta_r2",
            "aic_competitor",
            "aic_full",
            "delta_aic_full_minus_competitor",
            "delta_aic_competitor_minus_full",
            "bic_competitor",
            "bic_full",
            "delta_bic_full_minus_competitor",
            "delta_bic_competitor_minus_full",
            "likelihood_ratio_chi2",
            "likelihood_ratio_p",
            "partial_coefficient",
            "partial_coefficient_se",
            "partial_coefficient_ci_low",
            "partial_coefficient_ci_high",
        ]
    ]
    primary.to_csv(
        OUT / "published_upr_head_to_head_per_cohort.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(sensitivity_rows).to_csv(
        OUT / "published_upr_head_to_head_sensitivity.tsv",
        sep="\t",
        index=False,
    )

    meta_rows = []
    leave_rows = []
    grouped_fold_rows = []
    for comparator, _ in comparisons:
        result = meta_compare(all_scores, comparator)
        grouped, folds = grouped_cohort_cv(all_scores, comparator)
        result.update(grouped)
        result.update({"comparison": comparator})
        meta_rows.append(result)
        leave_rows.append(leave_one_cohort(all_scores, comparator))
        folds.insert(0, "comparison", comparator)
        grouped_fold_rows.append(folds)
    meta = pd.DataFrame(meta_rows)
    meta.to_csv(
        OUT / "published_upr_head_to_head_meta.tsv",
        sep="\t",
        index=False,
    )
    leave = pd.concat(leave_rows, ignore_index=True)
    leave.to_csv(
        OUT / "published_upr_head_to_head_leave_one_cohort.tsv",
        sep="\t",
        index=False,
    )
    pd.concat(grouped_fold_rows, ignore_index=True).to_csv(
        OUT / "published_upr_head_to_head_grouped_cv_folds.tsv",
        sep="\t",
        index=False,
    )

    definitions = []
    for model_name, weights, source, provenance in [
        (
            "Ouyang7_2024",
            OUYANG7_2024,
            "10.18632/aging.205784",
            "published Cox-score coefficients",
        ),
        (
            "NOX514_2026",
            NOX514_2026_DIGITIZED,
            "10.1016/j.tranon.2026.102780",
            "Cox coefficients digitized from Figure 4H; no machine-readable coefficient table distributed",
        ),
    ]:
        for gene, weight in weights.items():
            definitions.append(
                {
                    "model": model_name,
                    "gene": gene,
                    "weight": weight,
                    "weight_direction": "risk" if weight > 0 else "protective",
                    "source_doi": source,
                    "provenance": provenance,
                }
            )
    pd.DataFrame(definitions).to_csv(
        OUT / "published_upr_head_to_head_definitions.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(coverage_rows).to_csv(
        OUT / "published_upr_head_to_head_gene_coverage.tsv",
        sep="\t",
        index=False,
    )

    summary = {
        "analysis": "same-sample head-to-head of FISUS40 against Ouyang7_2024 and NOX514_2026",
        "outcome": "K_FISUS40_residual",
        "cohorts": sorted(all_scores["cohort"].unique().tolist()),
        "n_by_cohort": (
            all_scores.groupby("cohort").size().astype(int).to_dict()
        ),
        "primary_rows": primary.to_dict(orient="records"),
        "meta": meta.to_dict(orient="records"),
        "leave_one_cohort": leave.to_dict(orient="records"),
        "missing_gene_rows": 0,
        "nox5_14_model_note": (
            "The article does not distribute a coefficient table. "
            "Primary NOX5 comparison uses Cox coefficients digitized from Figure 4H; "
            "sign-only and rank-score proxies are reported as sensitivity analyses."
        ),
        "random_seed": SEED,
    }
    (OUT / "published_upr_head_to_head_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(meta.to_dict(orient="records"), indent=2))
    print(primary.to_string(index=False))


if __name__ == "__main__":
    main()
