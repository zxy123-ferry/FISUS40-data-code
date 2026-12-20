from __future__ import annotations
import os

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.spatial import cKDTree
from scipy.stats import chi2, kruskal, mannwhitneyu, wilcoxon
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/revision_v17_novelty_20261125"))
ANA = ROOT / "analysis"
ADV = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
REG = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))
SOURCE = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1"))
sys.path[:0] = [
    str(ROOT / "scripts"),
    str(ADV / "scripts"),
    str(REG),
    str(SOURCE / "scripts"),
]
import novelty_bulk_analysis as nb  # noqa: E402


STATES = ["G+C+", "G+C-", "G-C+", "G-C-"]
BASE_COVARIATES = [
    "FOXM1_signature",
    "Epi",
    "immune",
    "stromal",
    "CAF",
    "plasma",
    "chief",
]
SPATIAL_COVARIATES = [
    "FOXM1_signature",
    "Epi",
    "plasma",
    "chief",
    "CAF",
    "myeloid",
    "T_cell",
    "TLS",
]


def classify_states(frame, threshold=0.0):
    frame = frame.copy()
    frame["four_state"] = np.select(
        [
            frame["G"].gt(threshold) & frame["C"].gt(threshold),
            frame["G"].gt(threshold) & frame["C"].le(threshold),
            frame["G"].le(threshold) & frame["C"].gt(threshold),
        ],
        ["G+C+", "G+C-", "G-C+"],
        default="G-C-",
    )
    return frame


def auc_score(y, score):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pos = score[y == 1]
    neg = score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    comparisons = (pos[:, None] > neg[None, :]).mean()
    ties = (pos[:, None] == neg[None, :]).mean()
    return float(comparisons + 0.5 * ties)


def repeated_cv_auc(y, x, folds=5, repeats=25, seed=20261341):
    """Repeated stratified cross-validation with mild L2 regularisation."""
    y = np.asarray(y, dtype=int)
    x = np.asarray(x, dtype=float)
    aucs = []
    for repeat in range(repeats):
        splitter = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed + repeat,
        )
        pred = np.full(len(y), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for train, test in splitter.split(x, y):
                model = LogisticRegression(
                    C=1.0,
                    solver="lbfgs",
                    max_iter=3000,
                    random_state=seed,
                )
                model.fit(x[train], y[train])
                pred[test] = model.predict_proba(x[test])[:, 1]
        aucs.append(auc_score(y, pred))
    aucs = np.asarray(aucs, dtype=float)
    lower, upper = np.quantile(aucs, [0.025, 0.975])
    return {
        "cv_auc_mean": float(np.mean(aucs)),
        "cv_auc_sd": float(np.std(aucs, ddof=1)),
        "cv_auc_ci_low": float(lower),
        "cv_auc_ci_high": float(upper),
        "cv_repeats": int(repeats),
    }


def bootstrap_median_ci(values, draws=5000, seed=20261361):
    values = np.asarray(pd.Series(values).dropna(), dtype=float)
    if len(values) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed + len(values))
    estimates = np.empty(draws, dtype=float)
    for draw in range(draws):
        estimates[draw] = np.median(rng.choice(values, size=len(values), replace=True))
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def standardize(frame, columns, cohort_id):
    frame = frame.copy()
    output = []
    for column in columns:
        values = frame[column].astype(float)
        output.append((values - values.mean()) / values.std(ddof=0))
    matrix = np.column_stack(output)
    return matrix


def fit_binary_models(cohort, frame):
    frame = frame.loc[frame["four_state"].isin(STATES)].copy()
    y = frame["four_state"].eq("G+C+").astype(int).to_numpy()
    if min(y.sum(), len(y) - y.sum()) < 8:
        return pd.DataFrame(), pd.DataFrame()
    frame["G_x_C"] = frame["G"].astype(float) * frame["C"].astype(float)
    x_base = standardize(frame, BASE_COVARIATES, cohort)
    x_full = standardize(frame, BASE_COVARIATES + ["FISUS40"], cohort)
    x_state = standardize(
        frame,
        BASE_COVARIATES + ["G", "C", "K_leave_signature_out", "G_x_C"],
        cohort,
    )
    x_state_full = standardize(
        frame,
        BASE_COVARIATES
        + ["G", "C", "K_leave_signature_out", "G_x_C", "FISUS40"],
        cohort,
    )
    base = sm.GLM(y, sm.add_constant(x_base), family=sm.families.Binomial()).fit()
    full = sm.GLM(y, sm.add_constant(x_full), family=sm.families.Binomial()).fit()
    state_model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=3000,
        random_state=20261341,
    ).fit(x_state, y)
    state_full_model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=3000,
        random_state=20261341,
    ).fit(x_state_full, y)
    lr = 2 * (full.llf - base.llf)
    p_full = full.pvalues[-1]
    beta = full.params[-1]
    ci = full.conf_int()[-1]
    model_specs = [
        (
            "cell_state_base",
            x_base,
            base,
            base.predict(),
        ),
        (
            "plus_G_C_K_GxC",
            x_state,
            state_model,
            state_model.predict_proba(x_state)[:, 1],
        ),
        (
            "plus_G_C_K_GxC_FISUS40",
            x_state_full,
            state_full_model,
            state_full_model.predict_proba(x_state_full)[:, 1],
        ),
    ]
    rows = []
    cv_by_model = {}
    for model_name, matrix, fitted, predictions in model_specs:
        cv = repeated_cv_auc(y, matrix)
        cv_by_model[model_name] = cv
        rows.append(
            {
                "cohort": cohort,
                "model": model_name,
                "n": len(frame),
                "n_GCplus": int(y.sum()),
                "aic": getattr(fitted, "aic", np.nan),
                "auc": auc_score(y, predictions),
                **cv,
            }
        )
    cv_state_gain = (
        cv_by_model["plus_G_C_K_GxC_FISUS40"]["cv_auc_mean"]
        - cv_by_model["plus_G_C_K_GxC"]["cv_auc_mean"]
    )
    coefficient = pd.DataFrame(
        [
            {
                "cohort": cohort,
                "term": "FISUS40",
                "OR_per_SD": math.exp(beta),
                "ci_low": math.exp(ci[0]),
                "ci_high": math.exp(ci[1]),
                "p": p_full,
                "delta_aic": base.aic - full.aic,
                "LR_chi2": lr,
                "LR_p": chi2.sf(lr, 1),
                "auc_gain": auc_score(y, full.predict()) - auc_score(y, base.predict()),
                "cv_auc_gain_cell_state": (
                    cv_by_model["plus_G_C_K_GxC_FISUS40"]["cv_auc_mean"]
                    - cv_by_model["cell_state_base"]["cv_auc_mean"]
                ),
                "cv_auc_gain_after_G_C_K": cv_state_gain,
            }
        ]
    )
    return pd.DataFrame(rows), coefficient


def fit_multinomial(cohort, frame):
    frame = frame.copy()
    if len(frame) < 60:
        return pd.DataFrame(), pd.DataFrame()
    code_map = {"G-C-": 0, "G+C-": 1, "G-C+": 2, "G+C+": 3}
    y = frame["four_state"].map(code_map)
    if y.isna().any():
        return pd.DataFrame(), pd.DataFrame()
    columns = BASE_COVARIATES + ["FISUS40"]
    matrix = standardize(frame, columns, cohort)
    try:
        model = sm.MNLogit(
            y.astype(int).to_numpy(),
            sm.add_constant(matrix),
        ).fit(disp=False, maxiter=200)
        params = model.params
        conf = model.conf_int()
        pvalues = model.pvalues
        params_array = np.asarray(params)
        conf_array = np.asarray(conf)
        pvalue_array = np.asarray(pvalues)
        group_labels = {1: "G+C-", 2: "G-C+", 3: "G+C+"}
        rows = []
        for group, label in group_labels.items():
            group_index = group - 1
            beta = params_array[group_index, -1]
            ci = (
                conf_array[group_index, -1, :]
                if conf_array.ndim == 3
                else conf.iloc[group_index, -1]
            )
            if isinstance(ci, pd.Series):
                ci_low, ci_high = ci.iloc[0], ci.iloc[1]
            else:
                ci_low, ci_high = ci[0], ci[1]
            rows.append(
                {
                    "cohort": cohort,
                    "state_vs_G-C-": label,
                    "OR_per_SD": math.exp(float(np.clip(beta, -50, 50))),
                    "ci_low": math.exp(float(np.clip(ci_low, -50, 50))),
                    "ci_high": math.exp(float(np.clip(ci_high, -50, 50))),
                    "p": pvalue_array[group_index, -1],
                    "coefficient": beta,
                }
            )
        fit = pd.DataFrame(
            [
                {
                    "cohort": cohort,
                    "n": len(frame),
                    "pseudo_r2": model.prsquared,
                    "aic": model.aic,
                    "llf": model.llf,
                }
            ]
        )
        return pd.DataFrame(rows), fit
    except Exception as exc:
        return pd.DataFrame(), pd.DataFrame(
            [{"cohort": cohort, "error": str(exc)}]
        )


def load_bulk():
    gene_sets = nb.ars.read_gmt()
    holdouts = nb.load_holdouts()
    rows = []
    counts = []
    summaries = []
    pairwise = []
    binary_models = []
    fisus_coefficients = []
    multinomial_coefficients = []
    multinomial_fits = []
    for cohort, (expression, base) in holdouts.items():
        z = nb.zscore_rows(expression)
        markers = pd.DataFrame(index=z.columns)
        markers["CAF"] = nb.mean_score(z, nb.CAF)
        markers["plasma"] = nb.mean_score(z, nb.PLASMA)
        markers["chief"] = nb.mean_score(z, nb.CHIEF)
        frame = base.join(markers, how="left")
        frame = classify_states(frame)
        frame["cohort"] = cohort
        rows.append(frame.reset_index(names="sample"))
        count = (
            frame["four_state"]
            .value_counts()
            .reindex(STATES, fill_value=0)
            .rename_axis("state")
            .reset_index(name="n")
        )
        count["fraction"] = count["n"] / count["n"].sum()
        count["cohort"] = cohort
        counts.append(count)
        summary = (
            frame.groupby("four_state")["FISUS40"]
            .agg(["count", "mean", "median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)])
            .reset_index()
        )
        summary.columns = ["state", "n", "mean", "median", "q1", "q3"]
        summary["cohort"] = cohort
        summaries.append(summary)
        groups = [
            frame.loc[frame["four_state"].eq(state), "FISUS40"].dropna()
            for state in STATES
        ]
        kp = kruskal(*groups).pvalue if all(len(group) > 2 for group in groups) else np.nan
        reference = frame.loc[frame["four_state"].eq("G-C-"), "FISUS40"]
        for state in STATES:
            values = frame.loc[frame["four_state"].eq(state), "FISUS40"]
            p = (
                mannwhitneyu(values, reference, alternative="two-sided").pvalue
                if len(values) > 2 and len(reference) > 2
                else np.nan
            )
            pairwise.append(
                {
                    "cohort": cohort,
                    "state": state,
                    "n": len(values),
                    "median_FISUS40": values.median(),
                    "difference_vs_GCminus": values.median() - reference.median()
                    if len(reference)
                    else np.nan,
                    "mann_whitney_p_vs_GCminus": p,
                    "kruskal_p_all_states": kp,
                }
            )
        if cohort != "GSE208099":
            models, coefficient = fit_binary_models(cohort, frame)
            binary_models.append(models)
            fisus_coefficients.append(coefficient)
            multi_coeff, multi_fit = fit_multinomial(cohort, frame)
            multinomial_coefficients.append(multi_coeff)
            multinomial_fits.append(multi_fit)
    sample_table = pd.concat(rows, ignore_index=True)
    sample_table.to_csv(
        ANA / "four_state_bulk_sample_assignments.tsv",
        sep="\t",
        index=False,
    )
    counts = pd.concat(counts, ignore_index=True)
    counts.to_csv(ANA / "four_state_bulk_counts.tsv", sep="\t", index=False)
    summaries = pd.concat(summaries, ignore_index=True)
    summaries.to_csv(
        ANA / "four_state_bulk_fisus_summary.tsv",
        sep="\t",
        index=False,
    )
    pairwise = pd.DataFrame(pairwise)
    pairwise["pairwise_FDR"] = multipletests(
        pairwise["mann_whitney_p_vs_GCminus"].fillna(1),
        method="fdr_bh",
    )[1]
    pairwise.to_csv(
        ANA / "four_state_bulk_pairwise_tests.tsv",
        sep="\t",
        index=False,
    )
    all_pairwise_rows = []
    for cohort, frame in sample_table.groupby("cohort"):
        for index, state1 in enumerate(STATES):
            for state2 in STATES[index + 1:]:
                values1 = frame.loc[frame["four_state"].eq(state1), "FISUS40"]
                values2 = frame.loc[frame["four_state"].eq(state2), "FISUS40"]
                if len(values1) < 3 or len(values2) < 3:
                    continue
                all_pairwise_rows.append(
                    {
                        "cohort": cohort,
                        "state1": state1,
                        "state2": state2,
                        "n1": len(values1),
                        "n2": len(values2),
                        "median1": values1.median(),
                        "median2": values2.median(),
                        "difference": values1.median() - values2.median(),
                        "mann_whitney_p": mannwhitneyu(
                            values1,
                            values2,
                            alternative="two-sided",
                        ).pvalue,
                    }
                )
    all_pairwise = pd.DataFrame(all_pairwise_rows)
    all_pairwise["FDR"] = multipletests(
        all_pairwise["mann_whitney_p"],
        method="fdr_bh",
    )[1]
    all_pairwise.to_csv(
        ANA / "four_state_bulk_all_pairwise.tsv",
        sep="\t",
        index=False,
    )
    pd.concat(binary_models, ignore_index=True).to_csv(
        ANA / "four_state_bulk_binary_models.tsv",
        sep="\t",
        index=False,
    )
    pd.concat(fisus_coefficients, ignore_index=True).to_csv(
        ANA / "four_state_bulk_FISUS_coefficients.tsv",
        sep="\t",
        index=False,
    )
    pd.concat(multinomial_coefficients, ignore_index=True).to_csv(
        ANA / "four_state_bulk_multinomial_FISUS.tsv",
        sep="\t",
        index=False,
    )
    pd.concat(multinomial_fits, ignore_index=True).to_csv(
        ANA / "four_state_bulk_multinomial_fits.tsv",
        sep="\t",
        index=False,
    )


def neighbor_means(section_frame, focal_frame, columns, k=6):
    """Compute focal-spot neighbour means on the complete Visium section graph.

    The graph is always built from every spot in the section. G+C+ focal spots
    are queried only after graph construction; they are never used as the
    graph universe. This preserves the original Visium six-neighbour geometry.
    """
    section_coordinates = section_frame[["array_row", "array_col"]].to_numpy(float)
    focal_coordinates = focal_frame[["array_row", "array_col"]].to_numpy(float)
    if not set(focal_frame["barcode"].astype(str)).issubset(
        set(section_frame["barcode"].astype(str))
    ):
        raise ValueError("Every focal spot must belong to the complete-section graph.")
    _, indices = cKDTree(section_coordinates).query(
        focal_coordinates,
        k=min(k + 1, len(section_coordinates)),
    )
    if indices.ndim == 1:
        indices = indices[:, None]
    section_barcode = section_frame["barcode"].astype(str).to_numpy()
    position = {barcode: row for row, barcode in enumerate(section_barcode)}
    focal_rows = focal_frame["barcode"].astype(str).map(position).to_numpy(int)
    focal_neighbors = []
    for focal_row, candidate_rows in zip(focal_rows, indices):
        candidate_rows = [
            int(row) for row in np.asarray(candidate_rows).ravel() if int(row) != focal_row
        ][:k]
        focal_neighbors.append(candidate_rows)
    output = focal_frame[columns].copy()
    for column in columns:
        values = section_frame[column].to_numpy(float)
        output[f"neighbor_{column}"] = [
            values[neighbors].mean() for neighbors in focal_neighbors
        ]
    output[["array_row", "array_col", "donor", "section"]] = focal_frame[
        ["array_row", "array_col", "donor", "section"]
    ].to_numpy()
    return output


def neighbor_distance_audit(spots):
    """Quantify distance inflation from using only G+C+ spots as neighbours."""
    rows = []
    for (cohort, section), frame in spots.groupby(["cohort", "section"]):
        focal = frame.loc[frame["four_state"].eq("G+C+")].copy()
        if len(focal) < 7:
            continue
        all_coordinates = frame[["array_row", "array_col"]].to_numpy(float)
        focal_coordinates = focal[["array_row", "array_col"]].to_numpy(float)
        all_distances = np.sort(
            cKDTree(all_coordinates).query(focal_coordinates, k=7)[0], axis=1
        )
        gcplus_distances = np.sort(
            cKDTree(focal_coordinates).query(focal_coordinates, k=7)[0], axis=1
        )
        # Column 6 is the sixth neighbour after the zero-distance self match.
        all_sixth = all_distances[:, 6]
        gcplus_sixth = gcplus_distances[:, 6]
        valid = all_sixth > 0
        ratio = gcplus_sixth[valid] / all_sixth[valid]
        rows.append(
            {
                "cohort": cohort,
                "section": section,
                "n_spots": len(frame),
                "n_GCplus": len(focal),
                "graph_scope": "complete_section_all_spots",
                "comparison_scope": "nearest_GCplus_spots",
                "median_sixth_distance_ratio": float(np.median(ratio)),
                "p95_sixth_distance_ratio": float(np.quantile(ratio, 0.95)),
                "max_sixth_distance_ratio": float(np.max(ratio)),
                "median_implied_area_ratio": float(np.median(ratio**2)),
                "max_implied_area_ratio": float(np.max(ratio**2)),
            }
        )
    audit = pd.DataFrame(rows)
    audit.to_csv(
        ANA / "four_state_spatial_graph_audit.tsv",
        sep="\t",
        index=False,
    )
    return audit


def analyze_spatial():
    spots = pd.read_csv(ANA / "spatial_v17_spots.tsv.gz", sep="\t")
    spots = classify_states(spots)
    spots["FISUS40_within_section_z"] = spots.groupby("section")["FISUS40"].transform(
        lambda values: (values - values.mean()) / values.std(ddof=0)
    )
    spots.to_csv(
        ANA / "four_state_spatial_spot_assignments.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    graph_audit = neighbor_distance_audit(spots)
    summaries = []
    donor_tests = []
    niche_tests = []
    for cohort, cohort_frame in spots.groupby("cohort"):
        for section, frame in cohort_frame.groupby("section"):
            quantile = frame["FISUS40"].quantile(0.75)
            summaries.append(
                {
                    "cohort": cohort,
                    "section": section,
                    "donor": frame["donor"].iloc[0],
                    "n_spots": len(frame),
                    **{
                        f"n_{state}": int(frame["four_state"].eq(state).sum())
                        for state in STATES
                    },
                    **{
                        f"fraction_{state}": float(frame["four_state"].eq(state).mean())
                        for state in STATES
                    },
                    "FISUS40_median_G+C+": frame.loc[
                        frame["four_state"].eq("G+C+"), "FISUS40"
                    ].median(),
                    "FISUS40_median_other": frame.loc[
                        frame["four_state"].ne("G+C+"), "FISUS40"
                    ].median(),
                    "FISUS40_high_fraction_G+C+": float(
                        frame.loc[frame["four_state"].eq("G+C+"), "FISUS40"].ge(quantile).mean()
                    )
                    if frame["four_state"].eq("G+C+").any()
                    else np.nan,
                    "FISUS40_high_fraction_other": float(
                        frame.loc[frame["four_state"].ne("G+C+"), "FISUS40"].ge(quantile).mean()
                    )
                    if frame["four_state"].ne("G+C+").any()
                    else np.nan,
                }
            )
            gcplus = frame[frame["four_state"].eq("G+C+")].copy()
            if len(gcplus) >= 40:
                cutoff = gcplus["FISUS40"].quantile(0.75)
                gcplus["FISUS_high_GCplus"] = gcplus["FISUS40"].ge(cutoff)
                neighborhood = neighbor_means(
                    frame,
                    gcplus,
                    [
                        "full_residual_K",
                        "plasma",
                        "chief",
                        "CAF",
                        "TLS",
                        "macrophage",
                        "tumor_core",
                        "Epi",
                    ],
                )
                neighborhood["FISUS_high_GCplus"] = gcplus[
                    "FISUS_high_GCplus"
                ]
                for column in [
                    "neighbor_full_residual_K",
                    "neighbor_plasma",
                    "neighbor_chief",
                    "neighbor_CAF",
                    "neighbor_TLS",
                    "neighbor_macrophage",
                    "neighbor_tumor_core",
                    "neighbor_Epi",
                ]:
                    high = neighborhood.loc[neighborhood["FISUS_high_GCplus"], column]
                    low = neighborhood.loc[~neighborhood["FISUS_high_GCplus"], column]
                    niche_tests.append(
                        {
                            "cohort": cohort,
                            "section": section,
                            "donor": frame["donor"].iloc[0],
                            "neighborhood_feature": column,
                            "high_mean": high.mean(),
                            "low_mean": low.mean(),
                            "difference": high.mean() - low.mean(),
                        }
                    )
        for donor, frame in cohort_frame.groupby("donor"):
            gcplus = frame.loc[frame["four_state"].eq("G+C+"), "FISUS40"]
            for state in [state for state in STATES if state != "G+C+"]:
                other = frame.loc[frame["four_state"].eq(state), "FISUS40"]
                donor_tests.append(
                    {
                        "cohort": cohort,
                        "donor": donor,
                        "comparison": f"G+C+_minus_{state}",
                        "n_G+C+": len(gcplus),
                        "n_other": len(other),
                        "difference": gcplus.mean() - other.mean(),
                    }
                )
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(
        ANA / "four_state_spatial_section_summary.tsv",
        sep="\t",
        index=False,
    )
    donor_frame = pd.DataFrame(donor_tests)
    donor_frame.to_csv(
        ANA / "four_state_spatial_donor_differences.tsv",
        sep="\t",
        index=False,
    )
    niche_frame = pd.DataFrame(niche_tests)
    niche_frame.to_csv(
        ANA / "four_state_spatial_niche_composition.tsv",
        sep="\t",
        index=False,
    )
    test_rows = []
    for (cohort, comparison), frame in donor_frame.groupby(["cohort", "comparison"]):
        values = frame["difference"].dropna()
        if len(values) < 3:
            continue
        ci_low, ci_high = bootstrap_median_ci(values)
        test_rows.append(
            {
                "cohort": cohort,
                "comparison": comparison,
                "n_donors": len(values),
                "median_difference": values.median(),
                "positive_donors": int((values > 0).sum()),
                "wilcoxon_p": wilcoxon(values, alternative="two-sided").pvalue,
                "bootstrap_ci_low": ci_low,
                "bootstrap_ci_high": ci_high,
                "bootstrap_draws": 5000,
            }
        )
    donor_tests_frame = pd.DataFrame(test_rows)
    donor_tests_frame["FDR"] = multipletests(
        donor_tests_frame["wilcoxon_p"], method="fdr_bh"
    )[1]
    donor_tests_frame.to_csv(
        ANA / "four_state_spatial_donor_tests.tsv",
        sep="\t",
        index=False,
    )
    niche_summary = (
        niche_frame.groupby(["cohort", "neighborhood_feature"])["difference"]
        .agg(["median", "mean"])
        .reset_index()
    )
    niche_summary["positive_sections"] = niche_frame.groupby(
        ["cohort", "neighborhood_feature"]
    )["difference"].apply(lambda values: int((values > 0).sum())).values
    niche_summary["n_sections"] = niche_frame.groupby(
        ["cohort", "neighborhood_feature"]
    ).size().values
    niche_donors = (
        niche_frame.groupby(["cohort", "neighborhood_feature", "donor"])["difference"]
        .mean()
        .reset_index()
    )
    donor_summary_rows = []
    for (cohort, feature), donor_values in niche_donors.groupby(
        ["cohort", "neighborhood_feature"]
    ):
        values = donor_values["difference"].dropna()
        ci_low, ci_high = bootstrap_median_ci(values)
        donor_summary_rows.append(
            {
                "cohort": cohort,
                "neighborhood_feature": feature,
                "n_donors": len(values),
                "positive_donors": int((values > 0).sum()),
                "donor_median_difference": float(values.median()),
                "donor_bootstrap_ci_low": ci_low,
                "donor_bootstrap_ci_high": ci_high,
            }
        )
    niche_summary = niche_summary.merge(
        pd.DataFrame(donor_summary_rows),
        on=["cohort", "neighborhood_feature"],
        how="left",
    )
    niche_donors.to_csv(
        ANA / "four_state_spatial_niche_donor_values.tsv",
        sep="\t",
        index=False,
    )
    niche_summary.to_csv(
        ANA / "four_state_spatial_niche_summary.tsv",
        sep="\t",
        index=False,
    )
    gee_rows = []
    for cohort, frame in spots.groupby("cohort"):
        y = frame["four_state"].eq("G+C+").astype(int).to_numpy()
        matrix = standardize(frame, ["FISUS40"] + SPATIAL_COVARIATES, cohort)
        design = sm.add_constant(matrix, has_constant="add")
        try:
            model = sm.GEE(
                y,
                design,
                groups=frame["section"].astype("category").cat.codes,
                family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable(),
            ).fit()
            beta = model.params[1]
            ci = model.conf_int()[1]
            gee_rows.append(
                {
                    "cohort": cohort,
                    "n_spots": len(frame),
                    "n_donors": frame["donor"].nunique(),
                    "n_sections": frame["section"].nunique(),
                    "cluster_unit": "section",
                    "analysis_role": "sensitivity",
                    "p_value_use": "not_for_primary_inference",
                    "term": "FISUS40",
                    "OR_per_SD": math.exp(beta),
                    "ci_low": math.exp(ci[0]),
                    "ci_high": math.exp(ci[1]),
                    "p": model.pvalues[1],
                }
            )
        except Exception as exc:
            gee_rows.append(
                {
                    "cohort": cohort,
                    "n_spots": len(frame),
                    "n_donors": frame["donor"].nunique(),
                    "n_sections": frame["section"].nunique(),
                    "cluster_unit": "section",
                    "analysis_role": "sensitivity",
                    "p_value_use": "not_for_primary_inference",
                    "term": "FISUS40",
                    "error": str(exc),
                }
            )
        for comparison_state in ["G+C-", "G-C+"]:
            subset = frame[
                frame["four_state"].isin(["G+C+", comparison_state])
            ].copy()
            y_pair = subset["four_state"].eq("G+C+").astype(int).to_numpy()
            pair_matrix = standardize(
                subset, ["FISUS40"] + SPATIAL_COVARIATES, cohort
            )
            try:
                pair_model = sm.GEE(
                    y_pair,
                    sm.add_constant(pair_matrix, has_constant="add"),
                    groups=subset["section"].astype("category").cat.codes,
                    family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Exchangeable(),
                ).fit()
                beta = pair_model.params[1]
                ci = pair_model.conf_int()[1]
                gee_rows.append(
                    {
                        "cohort": cohort,
                        "n_spots": len(subset),
                        "n_donors": subset["donor"].nunique(),
                        "n_sections": subset["section"].nunique(),
                        "cluster_unit": "section",
                        "analysis_role": "sensitivity",
                        "p_value_use": "not_for_primary_inference",
                        "term": f"FISUS40_G+C+_vs_{comparison_state}",
                        "OR_per_SD": math.exp(beta),
                        "ci_low": math.exp(ci[0]),
                        "ci_high": math.exp(ci[1]),
                        "p": pair_model.pvalues[1],
                    }
                )
            except Exception as exc:
                gee_rows.append(
                    {
                        "cohort": cohort,
                        "n_spots": len(subset),
                        "n_donors": subset["donor"].nunique(),
                        "n_sections": subset["section"].nunique(),
                        "cluster_unit": "section",
                        "analysis_role": "sensitivity",
                        "p_value_use": "not_for_primary_inference",
                        "term": f"FISUS40_G+C+_vs_{comparison_state}",
                        "error": str(exc),
                    }
                )
    pd.DataFrame(gee_rows).to_csv(
        ANA / "four_state_spatial_GEE.tsv", sep="\t", index=False
    )
    return summary_frame, donor_tests_frame, niche_summary, graph_audit


def main():
    load_bulk()
    spatial_summary, donor_tests, niche_summary, graph_audit = analyze_spatial()
    summary = {
        "bulk_cohorts": ["GSE84437", "GSE208099", "TCGA-STAD"],
        "spatial_cohorts": ["GSE270678", "GSE251950"],
        "bulk_states": STATES,
        "spatial_neighbor_graph": "complete_section_all_spots",
        "spatial_niche_focal_spots": "G+C+",
        "spatial_section_rows": len(spatial_summary),
        "spatial_donor_tests": len(donor_tests),
        "spatial_niche_summary_rows": len(niche_summary),
        "spatial_graph_audit_rows": len(graph_audit),
    }
    (ANA / "four_state_taxonomy_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
