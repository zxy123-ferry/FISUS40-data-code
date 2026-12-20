from __future__ import annotations
import os

import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t, wilcoxon


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/revision_v17_novelty_20261125"))
V18 = ROOT / "v18_stats_bridge_20261126"
OUT = V18 / "analysis"
V17 = ROOT / "package_taxonomy_v4_20261126_final"
SOURCE = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1"))
EXPANSION = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/dataset_expansion_20261121"))
REG = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))

sys.path[:0] = [
    str(V17 / "scripts"),
    str(REG),
    str(SOURCE / "scripts"),
]
import analysis_lib as ars  # noqa: E402


SERIES_FILES = {
    "GSE13911": EXPANSION / "raw" / "GSE13911_series_matrix.txt.gz",
    "GSE65801": EXPANSION / "round5" / "raw" / "GSE65801_series_matrix.txt.gz",
    "GSE51575": EXPANSION / "round5" / "raw" / "GSE51575_series_matrix.txt.gz",
    "GSE33335": EXPANSION / "round5" / "raw" / "GSE33335_series_matrix.txt.gz",
}
MAPPINGS = {
    "GSE13911": SOURCE / "data" / "raw" / "platforms" / "GPL570_derived_mapping.tsv",
    "GSE65801": EXPANSION / "failed_downloads" / "GPL14550_platform.txt.partial",
    "GSE51575": EXPANSION / "round5" / "platforms" / "GPL13607_feature_symbol_mapping.tsv",
    "GSE33335": EXPANSION / "round5" / "platforms" / "GPL5175_symbol_mapping.tsv",
}


def zscore_rows(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.apply(lambda row: row.fillna(row.median()), axis=1)
    return frame.sub(frame.mean(axis=1), axis=0).div(
        frame.std(axis=1).replace(0, np.nan), axis=0
    ).fillna(0)


def load_gene_set(gene_sets: dict[str, list[str]], name: str) -> list[str]:
    return list(gene_sets[name])


def score_from_expression(
    expression: pd.DataFrame,
    fisus_genes: list[str],
    gene_sets: dict[str, list[str]],
) -> pd.DataFrame:
    expression = expression.copy()
    expression.index = expression.index.astype(str).str.upper()
    expression = expression.apply(pd.to_numeric, errors="coerce")
    expression = expression.groupby(level=0).mean().dropna(how="all")
    z = zscore_rows(expression)
    scores = pd.DataFrame(index=z.columns)
    for name, genes in {
        "FISUS40": fisus_genes,
        "G": gene_sets["Glycolysis"],
        "C": gene_sets["CELL_CYCLE"],
        "Epi": ["EPCAM", "KRT7", "KRT8", "KRT18", "KRT19"],
    }.items():
        present = [gene for gene in genes if gene in z.index]
        required = 3 if name == "Epi" else 5
        if len(present) < required:
            raise ValueError(f"{name}: only {len(present)} genes present")
        scores[name] = z.loc[present].mean(axis=0)
    scores["K"] = np.minimum(scores["G"], scores["C"])
    return scores


def parse_series_matrix(path: Path, mapping_path: Path) -> pd.DataFrame:
    if mapping_path.suffix == ".partial":
        skip_rows = 0
        with mapping_path.open("r", encoding="utf-8", errors="replace") as handle:
            for index, line in enumerate(handle):
                if line.startswith("ID\t"):
                    skip_rows = index
                    break
        mapping = pd.read_csv(mapping_path, sep="\t", skiprows=skip_rows)
    else:
        mapping = pd.read_csv(mapping_path, sep="\t")
    probe_column = mapping.columns[0]
    symbol_column = next(
        (
            column
            for column in ["GENE_SYMBOL", "symbol", "Symbol"]
            if column in mapping.columns
        ),
        mapping.columns[1],
    )
    mapping = mapping[[probe_column, symbol_column]].dropna()
    mapping["probe"] = mapping[probe_column].astype(str)
    mapping["symbol"] = mapping[symbol_column].astype(str).str.upper()
    probe_to_symbol = dict(zip(mapping["probe"], mapping["symbol"]))

    rows = []
    header = None
    sample_ids = None
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        in_table = False
        for line in handle:
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if not in_table:
                if line.startswith("!Sample_geo_accession"):
                    values = [
                        value.strip().strip('"')
                        for value in line.rstrip("\n").split("\t")[1:]
                    ]
                    sample_ids = values
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            values = [
                value.strip().strip('"')
                for value in line.rstrip("\n").split("\t")
            ]
            if header is None:
                header = values
                continue
            probe = values[0]
            symbol = probe_to_symbol.get(probe)
            if not symbol:
                continue
            rows.append([symbol, *values[1:]])
    if header is None or sample_ids is None:
        raise ValueError(f"Could not parse {path}")
    frame = pd.DataFrame(rows, columns=["symbol", *header[1:]])
    frame = frame.set_index("symbol")
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.groupby(level=0).mean().dropna(how="all")
    return frame


def load_sample_metadata() -> pd.DataFrame:
    new = pd.read_csv(
        EXPANSION / "analysis" / "new_cohort_sample_scores.tsv", sep="\t"
    )
    gse13911 = new.loc[new["accession"].eq("GSE13911")].copy()
    gse13911["group"] = gse13911["group"].str.lower()
    gse13911 = gse13911[["sample", "accession", "pair", "group"]]

    round5 = pd.read_csv(
        EXPANSION / "round5" / "analysis" / "round5_sample_scores.tsv",
        sep="\t",
    )
    subsets = []
    for cohort in ["GSE65801", "GSE51575", "GSE33335"]:
        subset = round5.loc[round5["accession"].eq(cohort)].copy()
        subset["group"] = subset["group"].str.lower()
        subsets.append(subset[["sample", "accession", "pair", "group"]])
    round5_meta = pd.concat(subsets, ignore_index=True)

    gse66229 = pd.read_csv(
        SOURCE / "data" / "processed" / "GSE66229_cancer_normal_scores.tsv",
        sep="\t",
    )
    title = gse66229["raw_label"].astype(str).str.lower()
    gse66229["group"] = np.where(
        title.str.contains("tumor"),
        "tumor",
        np.where(title.str.contains("normal"), "normal", ""),
    )
    gse66229["pair"] = title.str.extract(r"patient\s+(\d+)", expand=False)
    gse66229 = gse66229.loc[
        gse66229["group"].isin(["tumor", "normal"]),
        ["sample_id", "group", "pair"],
    ].rename(columns={"sample_id": "sample"})
    gse66229["accession"] = "GSE66229"
    gse66229 = gse66229[["sample", "accession", "pair", "group"]]

    gse214_all = pd.read_csv(
        SOURCE
        / "analysis"
        / "round5_20261119"
        / "bulk"
        / "round5_bulk_sample_scores.tsv",
        sep="\t",
    )
    gse214 = gse214_all.loc[gse214_all["cohort"].eq("GSE214293")].copy()
    gse214["group"] = gse214["stage"].str.lower().replace({"normal": "normal"})
    gse214["pair"] = gse214["patient"].astype(str)
    gse214 = gse214.rename(columns={"sample_id": "sample", "cohort": "accession"})
    gse214 = gse214[["sample", "accession", "pair", "group"]]

    return pd.concat([gse13911, round5_meta, gse66229, gse214], ignore_index=True)


def build_expression_frame(
    cohort: str,
    fisus_genes: list[str],
    gene_sets: dict[str, list[str]],
) -> pd.DataFrame:
    if cohort == "GSE66229":
        expression = pd.read_csv(
            SOURCE / "data" / "processed" / "GSE66229_gene_expression.csv.gz",
            index_col=0,
        )
    elif cohort == "GSE214293":
        expression = pd.read_csv(
            SOURCE
            / "data"
            / "external"
            / "dataset_expansion_round5_20261119"
            / "raw"
            / "GSE214293"
            / "suppl"
            / "GSE214293_FPKM_processed_file.csv.gz",
            index_col=0,
        )
        metadata_columns = [
            column
            for column in expression.columns
            if column.startswith(("gene_", "GO_", "pathway", "description", "TF_family"))
        ]
        expression = expression.drop(columns=metadata_columns, errors="ignore")
    else:
        expression = parse_series_matrix(
            SERIES_FILES[cohort], MAPPINGS[cohort]
        )
    expression.index = expression.index.astype(str).str.upper()
    fisus_coverage = len(
        set(expression.index) & {gene.upper() for gene in fisus_genes}
    )
    if fisus_coverage < 5:
        return None
    return score_from_expression(expression, fisus_genes, gene_sets)


def fit_adjusted_binary(
    frame: pd.DataFrame,
    outcome: str,
    predictor: str,
    covariates: list[str],
) -> dict[str, float]:
    data = frame[[outcome, predictor, *covariates]].dropna().copy()
    design = sm.add_constant(data[[predictor, *covariates]], has_constant="add")
    model = sm.OLS(data[outcome], design).fit(
        cov_type="HC3"
    ) if len(data) >= len(design.columns) + 3 else sm.OLS(
        data[outcome], design
    ).fit()
    beta = float(model.params[predictor])
    ci = model.conf_int().loc[predictor]
    return {
        "estimate": beta,
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "p": float(model.pvalues[predictor]),
        "n_pairs": len(data),
    }


def random_effects(effects: np.ndarray, variances: np.ndarray) -> dict[str, float]:
    k = len(effects)
    fixed_weights = 1.0 / variances
    fixed_mean = np.sum(fixed_weights * effects) / np.sum(fixed_weights)
    q_stat = np.sum(fixed_weights * (effects - fixed_mean) ** 2)
    denominator = np.sum(fixed_weights) - np.sum(fixed_weights**2) / np.sum(
        fixed_weights
    )
    tau2 = max(0.0, (q_stat - (k - 1)) / denominator) if denominator > 0 else 0.0
    weights = 1.0 / (variances + tau2)
    estimate = np.sum(weights * effects) / np.sum(weights)
    hksj_se = math.sqrt(
        np.sum(weights * (effects - estimate) ** 2)
        / ((k - 1) * np.sum(weights))
    )
    critical = t.ppf(0.975, k - 1)
    return {
        "k_cohorts": k,
        "estimate": float(estimate),
        "ci_low": float(estimate - critical * hksj_se),
        "ci_high": float(estimate + critical * hksj_se),
        "p": float(2 * t.sf(abs(estimate / hksj_se), k - 1)),
        "I2": float(max(0.0, (q_stat - (k - 1)) / q_stat))
        if q_stat > 0
        else 0.0,
        "tau2": tau2,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gene_sets = ars.read_gmt()
    fisus_genes = pd.read_csv(
        Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
        / "analysis"
        / "FISUS40_frozen_genes.tsv",
        sep="\t",
    )["gene"].tolist()
    metadata = load_sample_metadata()

    all_scores = []
    requested_cohorts = [
        "GSE66229",
        "GSE13911",
        "GSE65801",
        "GSE51575",
        "GSE33335",
        "GSE214293",
    ]
    coverage_rows = []
    for cohort in requested_cohorts:
        scores = build_expression_frame(cohort, fisus_genes, gene_sets)
        coverage_rows.append(
            {
                "cohort": cohort,
                "fisus_bridge_included": scores is not None,
                "reason": "observed_genes_at_least_5"
                if scores is not None
                else "platform_annotation_insufficient",
            }
        )
        if scores is None:
            continue
        scores = scores.reset_index().rename(columns={"index": "sample"})
        scores["accession"] = cohort
        all_scores.append(scores)
    pd.DataFrame(coverage_rows).to_csv(
        OUT / "v18_paired_gene_coverage.tsv", sep="\t", index=False
    )
    scores = pd.concat(all_scores, ignore_index=True)
    scores.to_csv(
        OUT / "v18_paired_sample_scores.tsv", sep="\t", index=False
    )

    merged = scores.merge(
        metadata, on=["sample", "accession"], how="inner"
    )
    pair_rows = []
    for (cohort, pair), frame in merged.groupby(["accession", "pair"]):
        frame = frame.drop_duplicates("group")
        if set(frame["group"].tolist()) != {"tumor", "normal"}:
            continue
        tumor = frame.loc[frame["group"].eq("tumor")].iloc[0]
        normal = frame.loc[frame["group"].eq("normal")].iloc[0]
        row = {
            "cohort": cohort,
            "pair": str(pair),
            "sample_tumor": tumor["sample"],
            "sample_normal": normal["sample"],
            "tumor_G": float(tumor["G"]),
            "normal_G": float(normal["G"]),
            "delta_G": float(tumor["G"] - normal["G"]),
            "tumor_C": float(tumor["C"]),
            "normal_C": float(normal["C"]),
            "delta_C": float(tumor["C"] - normal["C"]),
            "tumor_Epi": float(tumor["Epi"]),
            "normal_Epi": float(normal["Epi"]),
            "delta_Epi": float(tumor["Epi"] - normal["Epi"]),
            "tumor_FISUS40": float(tumor["FISUS40"]),
            "normal_FISUS40": float(normal["FISUS40"]),
            "delta_FISUS40": float(tumor["FISUS40"] - normal["FISUS40"]),
        }
        for name, g, c in [
            ("normal", normal["G"], normal["C"]),
            ("tumor", tumor["G"], tumor["C"]),
        ]:
            row[f"{name}_state"] = (
                "G+C+" if g > 0 and c > 0
                else "G+C-" if g > 0
                else "G-C+" if c > 0
                else "G-C-"
            )
        row["transition"] = f"{row['normal_state']}->{row['tumor_state']}"
        row["entered_G+C+"] = (
            row["normal_state"] != "G+C+" and row["tumor_state"] == "G+C+"
        )
        row["remained_G+C+"] = (
            row["normal_state"] == "G+C+" and row["tumor_state"] == "G+C+"
        )
        row["both_axes_up"] = row["delta_G"] > 0 and row["delta_C"] > 0
        pair_rows.append(row)
    paired = pd.DataFrame(pair_rows)
    paired.to_csv(
        OUT / "v18_paired_transition_samples.tsv", sep="\t", index=False
    )

    cohort_effects = []
    for cohort, frame in paired.groupby("cohort"):
        entered = frame["entered_G+C+"]
        same = frame["remained_G+C+"]
        not_joint = ~(entered | same)
        contrast_entered = fit_adjusted_binary(
            frame.assign(
                entered_target=entered.astype(int),
                not_joint_target=not_joint.astype(int),
            ),
            "delta_FISUS40",
            "entered_target",
            ["delta_G", "delta_C", "delta_Epi"],
        )
        contrast_entered["comparison"] = "entered_G+C+_vs_not_joint"
        contrast_both = fit_adjusted_binary(
            frame.assign(both_axes_up=frame["both_axes_up"].astype(int)),
            "delta_FISUS40",
            "both_axes_up",
            ["delta_G", "delta_C", "delta_Epi"],
        )
        contrast_both["comparison"] = "both_axes_up_vs_other"
        for contrast in [contrast_entered, contrast_both]:
            se = (contrast["ci_high"] - contrast["ci_low"]) / (
                2 * 1.959963984540054
            )
            cohort_effects.append(
                {
                    "cohort": cohort,
                    **contrast,
                    "se": se,
                    "n_entered": int(entered.sum()),
                    "n_remained": int(same.sum()),
                    "n_not_joint": int(not_joint.sum()),
                }
            )
    cohort_effects = pd.DataFrame(cohort_effects)
    cohort_effects.to_csv(
        OUT / "v18_paired_transition_effects.tsv", sep="\t", index=False
    )

    transition_summary = (
        paired.groupby(["cohort", "transition"])
        .agg(
            n_pairs=("pair", "size"),
            mean_delta_FISUS40=("delta_FISUS40", "mean"),
            median_delta_FISUS40=("delta_FISUS40", "median"),
            mean_delta_G=("delta_G", "mean"),
            mean_delta_C=("delta_C", "mean"),
        )
        .reset_index()
    )
    transition_summary["wilcoxon_p_FISUS40"] = np.nan
    for (cohort, transition), index in transition_summary.groupby(
        ["cohort", "transition"]
    ).groups.items():
        values = paired.loc[
            paired["cohort"].eq(cohort) & paired["transition"].eq(transition),
            "delta_FISUS40",
        ].dropna()
        if len(values) >= 5 and np.any(values != 0):
            transition_summary.loc[
                index, "wilcoxon_p_FISUS40"
            ] = wilcoxon(values, alternative="two-sided").pvalue
    transition_summary.to_csv(
        OUT / "v18_paired_transition_summary.tsv", sep="\t", index=False
    )

    meta_rows = []
    for comparison, frame in cohort_effects.groupby("comparison"):
        valid = frame.loc[
            frame["se"].gt(0) & np.isfinite(frame["estimate"])
        ]
        if len(valid) >= 3:
            meta = random_effects(
                valid["estimate"].to_numpy(float),
                valid["se"].to_numpy(float) ** 2,
            )
            meta_rows.append(
                {
                    "comparison": comparison,
                    "n_cohorts": len(valid),
                    **meta,
                }
            )
    pd.DataFrame(meta_rows).to_csv(
        OUT / "v18_paired_transition_meta.tsv", sep="\t", index=False
    )

    summary = {
        "n_pairs": len(paired),
        "cohort_pairs": paired.groupby("cohort").size().to_dict(),
        "entered_G+C+": int(paired["entered_G+C+"].sum()),
        "remained_G+C+": int(paired["remained_G+C+"].sum()),
        "both_axes_up": int(paired["both_axes_up"].sum()),
    }
    (OUT / "v18_paired_transition_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print("\nTransition effects:")
    print(cohort_effects.to_string(index=False))
    print("\nMeta:")
    print(pd.DataFrame(meta_rows).to_string(index=False))


if __name__ == "__main__":
    main()
