from __future__ import annotations
import os

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import wilcoxon


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/revision_v17_novelty_20261125"))
V17 = ROOT / "package_taxonomy_v4_20261126_final"
V18 = ROOT / "v18_stats_bridge_20261126"
OUT = V18 / "analysis"
SPOTS = V17 / "analysis" / "four_state_spatial_spot_assignments.tsv.gz"
NPZ = ROOT / "data" / "spatial_npz"
REFERENCE = OUT / "GSE134520_broad_cell_reference.tsv.gz"

CATEGORIES = ["epithelial", "immune", "stromal"]


def reference_markers(reference: pd.DataFrame, top_n: int = 200) -> dict[str, list[str]]:
    reference = reference.copy()
    reference.index = reference.index.astype(str).str.upper()
    selected = {}
    for category in CATEGORIES:
        others = reference[
            [column for column in CATEGORIES if column != category]
        ].max(axis=1)
        selected[category] = (
            (reference[category] - others).nlargest(top_n).index.tolist()
        )
    return selected


def bootstrap_interval(
    values: np.ndarray,
    rng: np.random.Generator,
    replicates: int = 10000,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        return np.nan, np.nan, np.nan
    draws = rng.choice(values, size=(replicates, len(values)), replace=True)
    means = draws.mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(
        np.quantile(means, 0.975)
    )


def score_section(
    npz_path: Path,
    section_rows: pd.DataFrame,
    markers: dict[str, list[str]],
) -> pd.DataFrame:
    loaded = np.load(npz_path, allow_pickle=True)
    barcodes = loaded["barcodes"].astype(str)
    genes = loaded["genes"].astype(str)
    counts = pd.DataFrame(
        loaded["counts"],
        index=barcodes,
        columns=genes,
    )
    totals = pd.Series(loaded["totals"].astype(float), index=barcodes)
    common = counts.index.intersection(section_rows["barcode"])
    counts = counts.loc[common]
    totals = totals.loc[common]
    log_expression = np.log1p(
        counts.div(totals.clip(lower=1), axis=0) * 1e6
    )
    z = log_expression.sub(log_expression.mean(axis=0), axis=1).div(
        log_expression.std(axis=0).replace(0, np.nan), axis=1
    )
    scores = pd.DataFrame(index=common)
    for category, members in markers.items():
        present = [gene for gene in members if gene in z.columns]
        if len(present) < 3:
            scores[f"independent_{category}"] = np.nan
        else:
            scores[f"independent_{category}"] = z[present].mean(axis=1)
    scores = scores.reset_index().rename(columns={"index": "barcode"})
    return section_rows.merge(scores, on="barcode", how="inner")


def adjusted_donor_effects(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    covariates = [f"independent_{category}" for category in CATEGORIES]
    for cohort, cohort_frame in frame.groupby("cohort"):
        for donor, donor_frame in cohort_frame.groupby("donor"):
            target = donor_frame.loc[
                donor_frame["four_state"].eq("G+C+")
            ]
            for comparison in ["G+C-", "G-C+"]:
                reference = donor_frame.loc[
                    donor_frame["four_state"].eq(comparison)
                ]
                if len(target) < 20 or len(reference) < 20:
                    continue
                data = pd.concat([target, reference], ignore_index=True)
                data["target"] = data["four_state"].eq("G+C+").astype(float)
                data = data.dropna(
                    subset=["FISUS40", "target", *covariates]
                )
                if len(data) < 20:
                    continue
                design = sm.add_constant(
                    data[["target", *covariates]], has_constant="add"
                )
                model = sm.OLS(data["FISUS40"], design).fit()
                rows.append(
                    {
                        "cohort": cohort,
                        "donor": donor,
                        "comparison": f"G+C+_minus_{comparison}",
                        "n_target": len(target),
                        "n_reference": len(reference),
                        "unadjusted_difference": float(
                            target["FISUS40"].mean()
                            - reference["FISUS40"].mean()
                        ),
                        "reference_adjusted_difference": float(
                            model.params["target"]
                        ),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reference = pd.read_csv(REFERENCE, sep="\t", index_col=0)
    markers = reference_markers(reference)
    marker_table = pd.DataFrame(
        [
            {
                "category": category,
                "rank": rank,
                "gene": gene,
            }
            for category, genes in markers.items()
            for rank, gene in enumerate(genes, start=1)
        ]
    )
    marker_table.to_csv(
        OUT / "v18_independent_reference_markers.tsv",
        sep="\t",
        index=False,
    )

    spots = pd.read_csv(SPOTS, sep="\t")
    scored = []
    for (cohort, section), section_rows in spots.groupby(["cohort", "section"]):
        path = NPZ / cohort / f"{section}.npz"
        if not path.exists():
            continue
        result = score_section(path, section_rows, markers)
        scored.append(result)
    scored = pd.concat(scored, ignore_index=True)
    scored.to_csv(
        OUT / "v18_independent_reference_spot_scores.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    donor_effects = adjusted_donor_effects(scored)
    donor_effects.to_csv(
        OUT / "v18_independent_reference_donor_effects.tsv",
        sep="\t",
        index=False,
    )
    rng = np.random.default_rng(20261126)
    summary_rows = []
    for (cohort, comparison), frame in donor_effects.groupby(
        ["cohort", "comparison"]
    ):
        values = frame["reference_adjusted_difference"].dropna().to_numpy(float)
        mean, ci_low, ci_high = bootstrap_interval(values, rng)
        raw = frame["unadjusted_difference"].dropna().to_numpy(float)
        summary_rows.append(
            {
                "cohort": cohort,
                "comparison": comparison,
                "n_donors": len(values),
                "mean_unadjusted_difference": float(raw.mean()),
                "mean_reference_adjusted_difference": mean,
                "bootstrap_ci_low": ci_low,
                "bootstrap_ci_high": ci_high,
                "positive_donors": int((values > 0).sum()),
                "wilcoxon_p": float(
                    wilcoxon(values, alternative="two-sided").pvalue
                )
                if len(values) >= 3 and np.any(values != 0)
                else np.nan,
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        OUT / "v18_independent_reference_summary.tsv",
        sep="\t",
        index=False,
    )
    metadata = {
        "reference": "GSE134520",
        "model": "donor-specific OLS of FISUS40 on state plus independent broad-cell marker scores",
        "marker_counts": {
            category: len(genes) for category, genes in markers.items()
        },
        "spatial_cells_scored": len(scored),
        "summary": summary.to_dict(orient="records"),
    }
    (OUT / "v18_independent_reference_summary.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
