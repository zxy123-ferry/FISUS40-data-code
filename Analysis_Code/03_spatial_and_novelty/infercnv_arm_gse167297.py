from __future__ import annotations
import os

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2
from scipy.stats import wilcoxon


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/revision_v17_novelty_20261125"))
ADV = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
REG = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/regulator_analysis_20261123"))
SOURCE = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1"))
RAW = ADV / "raw" / "GSE167297" / "extracted"
OUT = ROOT / "analysis"
import sys

sys.path[:0] = [
    str(ROOT / "scripts"),
    str(ADV / "scripts"),
    str(REG),
    str(SOURCE / "scripts"),
]
import analysis_lib as ars  # noqa: E402
import novelty_bulk_analysis as nb  # noqa: E402


def chromosome_arm_map() -> dict[str, str]:
    hgnc = pd.read_csv(
        Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/dataset_expansion_20261121"))
        / "platforms"
        / "hgnc_complete_set.txt",
        sep="\t",
        on_bad_lines="skip",
        engine="python",
    )
    mapping = {}
    pattern = re.compile(r"^(\d+|X|Y)([pq])")
    for symbol, location, group in zip(
        hgnc["symbol"], hgnc["location"], hgnc["locus_group"]
    ):
        if not isinstance(symbol, str) or group != "protein-coding gene":
            continue
        match = pattern.match(str(location))
        if match:
            mapping[symbol.upper()] = f"{match.group(1)}{match.group(2)}"
    return mapping


def needed_genes(gene_sets) -> set[str]:
    fisus = pd.read_csv(
        ADV / "analysis" / "FISUS40_frozen_genes.tsv",
        sep="\t",
    )["gene"].tolist()
    signature = pd.read_csv(
        REG / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
        sep="\t",
    )
    foxm1 = signature[
        signature["signature"].eq("FOXM1_activity_primary")
    ]["gene"].tolist()
    return (
        set(fisus)
        | set(foxm1)
        | set(gene_sets["Glycolysis"])
        | set(gene_sets["CELL_CYCLE"])
        | set(nb.AXIS)
        | set(nb.PLASMA)
        | set(nb.CHIEF)
        | set(nb.B_CELL)
        | set(nb.T_CELL)
        | set(nb.MYELOID)
        | set(nb.CAF)
        | set(nb.ENDOTHELIAL)
        | set(nb.EPITHELIAL)
    )


def read_sample(path: Path, assignments: pd.DataFrame, wanted: set[str], arm_map):
    labels = assignments.set_index("cell")["cell_type"]
    totals = assignments.set_index("cell")["total_counts"]
    selected_cells = labels.index[labels.isin(["epithelial", "chief"])]
    selected_positions = None
    arm_names = sorted(set(arm_map.values()))
    arm_sums = np.zeros((len(selected_cells), len(arm_names)), dtype=np.float64)
    arm_counts = np.zeros(len(arm_names), dtype=int)
    selected_rows = []
    arm_lookup = {arm: index for index, arm in enumerate(arm_names)}
    for chunk in pd.read_csv(
        path,
        sep="\t",
        index_col=0,
        chunksize=500,
        low_memory=False,
    ):
        chunk.index = chunk.index.astype(str).str.upper()
        if selected_positions is None:
            selected_positions = chunk.columns.get_indexer(selected_cells)
            if (selected_positions < 0).any():
                raise ValueError("Cell assignment and expression columns differ")
        values = np.nan_to_num(
            chunk.to_numpy(dtype=np.float32, copy=False),
            nan=0.0,
        )[:, selected_positions]
        arms = [arm_map.get(gene, "") for gene in chunk.index]
        for arm in arm_names:
            mask = np.array([value == arm for value in arms])
            arm_counts[arm_lookup[arm]] += int(mask.sum())
            if mask.any():
                arm_sums[:, arm_lookup[arm]] += values[mask].sum(
                    axis=0, dtype=np.float64
                )
        keep = chunk.index.isin(wanted)
        if keep.any():
            selected_rows.append(
                pd.DataFrame(
                    values[keep],
                    index=chunk.index[keep],
                    columns=selected_cells,
                )
            )
    selected = pd.concat(selected_rows, axis=0).groupby(level=0).sum()
    total = totals.reindex(selected_cells).to_numpy(float)
    arm_cpm = arm_sums / np.maximum(total[:, None], 1.0) * 1e6
    arm_log = np.log1p(arm_cpm)
    selected_cpm = selected.div(np.maximum(total, 1.0), axis=1) * 1e6
    selected_log = np.log1p(selected_cpm)
    return (
        pd.DataFrame(arm_log, index=selected_cells, columns=arm_names),
        arm_counts,
        selected_log,
        labels.loc[selected_cells],
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gene_sets = ars.read_gmt()
    wanted = needed_genes(gene_sets)
    arm_map = chromosome_arm_map()
    assignments = pd.read_csv(
        OUT / "GSE167297_cell_assignments.tsv.gz", sep="\t"
    )
    arm_frames = []
    score_frames = []
    count_tables = []
    for path in sorted(RAW.glob("*_CountMatrix.txt.gz")):
        sample = path.name.removesuffix("_CountMatrix.txt.gz")
        sample_assign = assignments[assignments["sample"].eq(sample)]
        arms, arm_counts, expression, labels = read_sample(
            path, sample_assign, wanted, arm_map
        )
        arms["sample"] = sample
        arms["donor"] = sample.split("_")[1]
        arms["layer"] = sample.split("_")[2]
        arms["cell_type"] = labels
        arm_frames.append(arms)
        z = nb.zscore_rows(expression)
        scores = pd.DataFrame(index=z.columns)
        fisus = pd.read_csv(
            ADV / "analysis" / "FISUS40_frozen_genes.tsv",
            sep="\t",
        )["gene"].tolist()
        signature = pd.read_csv(
            REG / "signature_analysis" / "FOXM1_activity_signature_genes.tsv",
            sep="\t",
        )
        foxm1 = signature[
            signature["signature"].eq("FOXM1_activity_primary")
        ]["gene"].tolist()
        scores["FISUS40"] = nb.mean_score(z, fisus)
        scores["G"] = nb.mean_score(z, gene_sets["Glycolysis"])
        scores["C"] = nb.mean_score(z, gene_sets["CELL_CYCLE"])
        scores["K"] = np.minimum(scores["G"], scores["C"])
        scores["FOXM1_signature"] = nb.mean_score(z, foxm1)
        scores["Epi"] = nb.mean_score(z, nb.EPITHELIAL)
        scores["sample"] = sample
        scores["donor"] = sample.split("_")[1]
        scores["layer"] = sample.split("_")[2]
        scores["cell_type"] = labels
        score_frames.append(scores.reset_index(names="cell"))
        count_tables.append(
            pd.DataFrame(
                {"arm": arms.columns[:-4], "n_genes": arm_counts}
            )
        )
        print(sample, arms.shape, flush=True)
    arm_data = pd.concat(arm_frames, axis=0)
    score_data = pd.concat(score_frames, ignore_index=True)
    arm_columns = [
        column for column in arm_data.columns
        if re.fullmatch(r"(?:\d+|X|Y)[pq]", str(column))
    ]
    normal = arm_data["layer"].eq("Normal")
    reference = arm_data.loc[normal, arm_columns]
    baseline = reference.mean(axis=0)
    scale = reference.std(axis=0).replace(0, np.nan)
    deviation = arm_data[arm_columns].sub(baseline, axis=1).div(scale, axis=1)
    deviation = deviation.sub(deviation.median(axis=1), axis=0)
    burden = deviation.abs().mean(axis=1)
    tumor = arm_data["layer"].ne("Normal")
    tumor_burden = burden.loc[tumor].to_numpy(float)
    centers, labels = kmeans2(
        tumor_burden[:, None],
        k=2,
        minit="++",
        seed=20261321,
    )
    malignant_cluster = int(np.argmax(centers[:, 0]))
    call = pd.Series("normal", index=arm_data.index)
    call.loc[tumor] = np.where(
        labels == malignant_cluster, "malignant", "non_malignant_tumor"
    )
    arm_data["CNV_burden"] = burden
    arm_data["malignant_call"] = call
    arm_data.index.name = "cell"
    arm_data.reset_index().to_csv(
        OUT / "GSE167297_arm_infercnv_calls.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    score_data = score_data.set_index("cell").join(
        arm_data[["CNV_burden", "malignant_call"]]
    ).reset_index()
    score_data.to_csv(
        OUT / "GSE167297_infercnv_cell_scores.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    pseudobulk_rows = []
    for (sample, call_name), frame in score_data.groupby(
        ["sample", "malignant_call"]
    ):
        pseudobulk_rows.append(
            {
                "sample": sample,
                "donor": frame["donor"].iloc[0],
                "layer": frame["layer"].iloc[0],
                "malignant_call": call_name,
                "n_cells": len(frame),
                "FISUS40": frame["FISUS40"].mean(),
                "K": frame["K"].mean(),
                "G": frame["G"].mean(),
                "C": frame["C"].mean(),
                "FOXM1_signature": frame["FOXM1_signature"].mean(),
                "Epi": frame["Epi"].mean(),
                "CNV_burden": frame["CNV_burden"].mean(),
            }
        )
    pseudobulk = pd.DataFrame(pseudobulk_rows)
    pseudobulk.to_csv(
        OUT / "GSE167297_infercnv_pseudobulk.tsv", sep="\t", index=False
    )
    tests = []
    for metric in ["FISUS40", "K", "C", "G", "FOXM1_signature"]:
        malignant = score_data.loc[
            score_data["malignant_call"].eq("malignant"), metric
        ]
        nonmalignant = score_data.loc[
            score_data["malignant_call"].eq("non_malignant_tumor"), metric
        ]
        normal_values = score_data.loc[
            score_data["malignant_call"].eq("normal"), metric
        ]
        tests.append(
            {
                "comparison": "malignant_vs_non_malignant_tumor",
                "metric": metric,
                "n_malignant": len(malignant),
                "n_non_malignant": len(nonmalignant),
                "malignant_mean": malignant.mean(),
                "non_malignant_mean": nonmalignant.mean(),
                "difference": malignant.mean() - nonmalignant.mean(),
            }
        )
        tests.append(
            {
                "comparison": "malignant_vs_normal",
                "metric": metric,
                "n_malignant": len(malignant),
                "n_non_malignant": len(normal_values),
                "malignant_mean": malignant.mean(),
                "non_malignant_mean": normal_values.mean(),
                "difference": malignant.mean() - normal_values.mean(),
            }
        )
    pd.DataFrame(tests).to_csv(
        OUT / "GSE167297_infercnv_cell_type_tests.tsv",
        sep="\t",
        index=False,
    )
    pd.concat(count_tables, ignore_index=True).drop_duplicates().to_csv(
        OUT / "GSE167297_arm_gene_counts.tsv",
        sep="\t",
        index=False,
    )
    print(pd.DataFrame(tests).to_string(index=False))
    print(pseudobulk.to_string(index=False))


if __name__ == "__main__":
    main()
