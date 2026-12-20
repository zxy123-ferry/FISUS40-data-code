from __future__ import annotations
import os

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/revision_v17_novelty_20261125"))
V18 = ROOT / "v18_stats_bridge_20261126"
OUT = V18 / "analysis"
COUNTS = OUT / "spatial_pseudobulk_counts.tsv.gz"
ADV = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
SOURCE = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1"))

sys.path.insert(0, str(SOURCE / "scripts"))
import analysis_lib as ars  # noqa: E402


def load_cpm() -> pd.DataFrame | None:
    raw = pd.read_csv(COUNTS, sep="\t")
    totals = raw.loc[raw["gene"].eq("__TOTAL__"), [
        "cohort",
        "section",
        "donor",
        "group",
        "count",
    ]].rename(columns={"count": "total"})
    genes = raw.loc[~raw["gene"].eq("__TOTAL__")].copy()
    genes = genes.merge(
        totals,
        on=["cohort", "section", "donor", "group"],
        how="left",
        validate="many_to_one",
    )
    genes["log_cpm"] = np.log1p(
        genes["count"] / genes["total"].clip(lower=1) * 1e6
    )
    return genes


def paired_gene_differences(genes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pair = (
        genes.pivot_table(
            index=["cohort", "section", "donor", "gene"],
            columns="group",
            values="log_cpm",
            aggfunc="first",
        )
        .reset_index()
        .dropna(subset=["FISUS_high", "FISUS_low"])
    )
    pair["delta"] = pair["FISUS_high"] - pair["FISUS_low"]
    section_coverage = pair.groupby(["cohort", "section", "gene"]).size()
    pair["present"] = True
    return pair, section_coverage.reset_index()


def gene_tests(pair: pd.DataFrame, fisus_genes: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    donor = (
        pair.groupby(["cohort", "donor", "gene"], as_index=False)["delta"].mean()
    )
    cohort_rows = []
    for (cohort, gene), frame in donor.groupby(["cohort", "gene"]):
        values = frame["delta"].dropna().to_numpy(float)
        if len(values) < 5:
            continue
        sd = values.std(ddof=1)
        cohort_rows.append(
            {
                "cohort": cohort,
                "gene": gene,
                "within_FISUS40": gene.upper() in fisus_genes,
                "n_donors": len(values),
                "mean_delta_log_cpm": float(values.mean()),
                "median_delta_log_cpm": float(np.median(values)),
                "hedges_g": float(values.mean() / sd)
                if sd > 0
                else np.nan,
                "positive_donors": int((values > 0).sum()),
                "wilcoxon_p": float(
                    wilcoxon(values, alternative="two-sided").pvalue
                )
                if np.any(values != 0)
                else np.nan,
            }
        )
    cohort_tests = pd.DataFrame(cohort_rows)
    cohort_tests["FDR_within_cohort"] = np.nan
    for cohort, index in cohort_tests.groupby("cohort").groups.items():
        frame = cohort_tests.loc[index]
        eligible = ~frame["within_FISUS40"]
        pvalues = frame.loc[eligible, "wilcoxon_p"].fillna(1.0)
        cohort_tests.loc[
            frame.loc[eligible].index, "FDR_within_cohort"
        ] = multipletests(pvalues, method="fdr_bh")[1]

    meta_rows = []
    for gene, frame in cohort_tests.groupby("gene"):
        frame = frame.loc[
            frame["n_donors"].ge(5)
            & np.isfinite(frame["mean_delta_log_cpm"])
            & np.isfinite(frame["hedges_g"])
        ]
        if len(frame) < 2:
            continue
        values = frame["mean_delta_log_cpm"].to_numpy(float)
        variances = (
            frame["mean_delta_log_cpm"].std(ddof=1) ** 2
            / frame["n_donors"]
        ).to_numpy(float)
        if not np.all(np.isfinite(variances)) or np.any(variances <= 0):
            variances = np.maximum(variances, 1e-8)
        weights = 1 / variances
        estimate = float(np.sum(weights * values) / np.sum(weights))
        se = float(np.sqrt(1 / np.sum(weights)))
        meta_rows.append(
            {
                "gene": gene,
                "within_FISUS40": gene.upper() in fisus_genes,
                "n_cohorts": len(frame),
                "meta_delta_log_cpm": estimate,
                "meta_se": se,
                "ci_low": estimate - 1.96 * se,
                "ci_high": estimate + 1.96 * se,
                "normal_p": float(
                    math.erfc(abs(estimate / se) / math.sqrt(2))
                ),
                "cohort_consistency": int((values > 0).sum()),
                "cohorts": ",".join(frame["cohort"]),
            }
        )
    meta = pd.DataFrame(meta_rows)
    eligible = ~meta["within_FISUS40"]
    meta["FDR"] = np.nan
    meta.loc[eligible, "FDR"] = multipletests(
        meta.loc[eligible, "normal_p"], method="fdr_bh"
    )[1]
    return cohort_tests, meta


def program_tests(
    pair: pd.DataFrame,
    gene_sets: dict[str, list[str]],
    excluded_genes: set[str] | None = None,
    universe: str = "all",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sections = pair.copy()
    # Use the SD across paired high/low section profiles as a stable
    # gene-level scale, rather than spot-level SD.
    sd = (
        pair[["cohort", "section", "gene", "FISUS_high", "FISUS_low"]]
        .melt(
            id_vars=["cohort", "section", "gene"],
            value_vars=["FISUS_high", "FISUS_low"],
            value_name="log_cpm",
        )
        .groupby(["cohort", "gene"])["log_cpm"]
        .std()
        .rename("gene_sd")
    )
    sections = sections.join(sd, on=["cohort", "gene"])
    sections["standardized_delta"] = np.where(
        sections["gene_sd"].gt(0),
        sections["delta"] / sections["gene_sd"],
        np.nan,
    )
    rows = []
    donor_rows = []
    for program, members in gene_sets.items():
        members = [gene.upper() for gene in members]
        if excluded_genes:
            members = [gene for gene in members if gene not in excluded_genes]
        subset = sections.loc[sections["gene"].isin(members)]
        if subset["gene"].nunique() < 5:
            continue
        per_section = (
            subset.groupby(["cohort", "section", "donor"], as_index=False)[
                "standardized_delta"
            ].mean()
        )
        per_section["program"] = program
        per_section["gene_universe"] = universe
        donor = (
            per_section.groupby(
                ["cohort", "donor", "program", "gene_universe"],
                as_index=False,
            )[
                "standardized_delta"
            ].mean()
        )
        donor_rows.append(donor)
        for cohort, frame in donor.groupby("cohort"):
            values = frame["standardized_delta"].dropna().to_numpy(float)
            if len(values) < 5:
                continue
            rows.append(
                {
                    "cohort": cohort,
                    "program": program,
                    "gene_universe": universe,
                    "genes_present": int(subset["gene"].nunique()),
                    "n_donors": len(values),
                    "mean_standardized_delta": float(values.mean()),
                    "positive_donors": int((values > 0).sum()),
                    "wilcoxon_p": float(
                        wilcoxon(values, alternative="two-sided").pvalue
                    )
                    if np.any(values != 0)
                    else np.nan,
                }
            )
    cohort_program = pd.DataFrame(rows)
    if not cohort_program.empty:
        cohort_program["FDR_within_cohort"] = np.nan
        for cohort, index in cohort_program.groupby("cohort").groups.items():
            pvalues = cohort_program.loc[index, "wilcoxon_p"].fillna(1.0)
            cohort_program.loc[index, "FDR_within_cohort"] = multipletests(
                pvalues, method="fdr_bh"
            )[1]
    donor_data = pd.concat(donor_rows, ignore_index=True) if donor_rows else pd.DataFrame()
    return cohort_program, donor_data


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fisus_genes = set(
        pd.read_csv(
            ADV / "analysis" / "FISUS40_frozen_genes.tsv", sep="\t"
        )["gene"].str.upper()
    )
    genes = load_cpm()
    pair, coverage = paired_gene_differences(genes)
    # Require a gene in at least 80% of sections in either cohort.
    coverage_count = coverage.groupby(["cohort", "gene"]).size().reset_index(
        name="n_sections_present"
    )
    section_count = pair.groupby("cohort")["section"].nunique().rename(
        "n_sections_total"
    )
    coverage_count = coverage_count.merge(
        section_count, on="cohort", how="left"
    )
    keep = coverage_count.loc[
        coverage_count["n_sections_present"]
        >= 0.8 * coverage_count["n_sections_total"],
        ["cohort", "gene"],
    ]
    pair = pair.merge(keep, on=["cohort", "gene"], how="inner")
    pair.to_csv(
        OUT / "v18_gcplus_paired_gene_differences.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    cohort_gene, meta_gene = gene_tests(pair, fisus_genes)
    cohort_gene.to_csv(
        OUT / "v18_gcplus_gene_tests_by_cohort.tsv",
        sep="\t",
        index=False,
    )
    meta_gene.to_csv(
        OUT / "v18_gcplus_gene_meta.tsv", sep="\t", index=False
    )
    gene_sets = ars.read_gmt()
    cohort_all, donor_all = program_tests(
        pair, gene_sets, excluded_genes=None, universe="all"
    )
    cohort_independent, donor_independent = program_tests(
        pair,
        gene_sets,
        excluded_genes=fisus_genes,
        universe="exclude_FISUS40",
    )
    cohort_program = pd.concat(
        [cohort_all, cohort_independent], ignore_index=True
    )
    donor_program = pd.concat(
        [donor_all, donor_independent], ignore_index=True
    )
    cohort_program.to_csv(
        OUT / "v18_gcplus_program_tests_by_cohort.tsv",
        sep="\t",
        index=False,
    )
    donor_program.to_csv(
        OUT / "v18_gcplus_program_donor_values.tsv",
        sep="\t",
        index=False,
    )
    meta_programs = []
    for (program, universe), frame in donor_program.groupby(
        ["program", "gene_universe"]
    ):
        values = []
        weights = []
        for cohort, cohort_frame in frame.groupby("cohort"):
            per_donor = cohort_frame["standardized_delta"].dropna()
            if len(per_donor) < 5:
                continue
            values.append(float(per_donor.mean()))
            weights.append(1 / (float(per_donor.var(ddof=1)) / len(per_donor)))
        if len(values) < 2:
            continue
        values = np.asarray(values)
        weights = np.asarray(weights)
        estimate = float(np.sum(values * weights) / np.sum(weights))
        se = float(np.sqrt(1 / np.sum(weights)))
        meta_programs.append(
            {
                "program": program,
                "gene_universe": universe,
                "n_cohorts": len(values),
                "meta_standardized_delta": estimate,
                "ci_low": estimate - 1.96 * se,
                "ci_high": estimate + 1.96 * se,
                "normal_p": float(
                    math.erfc(abs(estimate / se) / math.sqrt(2))
                ),
                "cohort_consistency": int((values > 0).sum()),
            }
        )
    meta_programs = pd.DataFrame(meta_programs)
    if not meta_programs.empty:
        meta_programs["FDR"] = multipletests(
            meta_programs["normal_p"], method="fdr_bh"
        )[1]
    meta_programs.to_csv(
        OUT / "v18_gcplus_program_meta.tsv", sep="\t", index=False
    )

    summary = {
        "n_sections": pair["section"].nunique(),
        "n_cohorts": pair["cohort"].nunique(),
        "n_genes_tested": len(meta_gene),
        "top_non_FISUS_genes": meta_gene.loc[
            ~meta_gene["within_FISUS40"]
        ]
        .sort_values("normal_p")
        .head(20)[["gene", "meta_delta_log_cpm", "normal_p", "FDR"]]
        .to_dict(orient="records"),
        "top_programs": meta_programs.loc[
            meta_programs["gene_universe"].eq("exclude_FISUS40")
        ].sort_values("normal_p")
        .head(15)[
            [
                "program",
                "meta_standardized_delta",
                "normal_p",
                "FDR",
            ]
        ]
        .to_dict(orient="records")
        if len(meta_programs)
        else [],
    }
    (OUT / "v18_gcplus_DE_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print("\nTop program results:")
    print(
        meta_programs.sort_values("normal_p").head(20).to_string(index=False)
        if len(meta_programs)
        else "none"
    )


if __name__ == "__main__":
    main()
