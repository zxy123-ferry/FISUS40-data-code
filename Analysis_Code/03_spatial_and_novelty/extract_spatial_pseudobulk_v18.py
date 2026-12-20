from __future__ import annotations
import os

import csv
import gzip
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/revision_v17_novelty_20261125"))
V17 = ROOT / "package_taxonomy_v4_20261126_final"
V18 = ROOT / "v18_stats_bridge_20261126"
ADV = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
EXPANSION = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/dataset_expansion_20261121"))
SPOTS = V17 / "analysis" / "four_state_spatial_spot_assignments.tsv.gz"
GMT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/1115paper1/data/raw/MSigDB_Hallmark_2020.gmt"))
FISUS = ADV / "analysis" / "FISUS40_frozen_genes.tsv"
OUT = V18 / "analysis" / "spatial_pseudobulk_counts.tsv.gz"
GSE270678 = (
    EXPANSION / "spatial_round10" / "extracted" / "GSE270678"
)
GSE251950 = ROOT / "data" / "spatial" / "GSE251950"


def wanted_genes() -> set[str]:
    genes = set()
    with GMT.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            genes.update(gene.upper() for gene in fields[2:] if gene)
    with FISUS.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        genes.update(
            row["gene"].upper()
            for row in reader
            if row.get("gene")
        )
    return genes


def load_groups() -> dict[str, dict[str, object]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with gzip.open(SPOTS, "rt", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            grouped[row["section"]].append(row)
    result = {}
    for section, rows in grouped.items():
        gcplus = [row for row in rows if row["four_state"] == "G+C+"]
        if len(gcplus) < 40:
            continue
        values = np.asarray(
            [float(row["FISUS40"]) for row in gcplus], dtype=float
        )
        high_cutoff = float(np.quantile(values, 0.75))
        low_cutoff = float(np.quantile(values, 0.25))
        high = {
            row["barcode"]
            for row in gcplus
            if float(row["FISUS40"]) >= high_cutoff
        }
        low = {
            row["barcode"]
            for row in gcplus
            if float(row["FISUS40"]) <= low_cutoff
        }
        if not high or not low:
            continue
        result[section] = {
            "cohort": rows[0]["cohort"],
            "donor": rows[0]["donor"],
            "high": high,
            "low": low,
        }
    return result


def section_paths() -> dict[tuple[str, str], Path]:
    paths = {}
    for path in GSE270678.glob("*_filtered_feature_bc_matrix.h5"):
        section = path.name.removesuffix("_filtered_feature_bc_matrix.h5")
        paths[("GSE270678", section)] = path
    for path in GSE251950.rglob("*_filtered_feature_bc_matrix.h5"):
        if path.name.startswith("20_00331"):
            section = "20_00331"
        elif path.name.startswith("21_"):
            section = "_".join(path.name.split("_")[:2])
        else:
            section = path.parent.name
        paths[("GSE251950", section)] = path
    return paths


def extract(
    path: Path,
    cohort: str,
    section: str,
    donor: str,
    high: set[str],
    low: set[str],
    wanted: set[str],
):
    with h5py.File(path, "r") as handle:
        matrix = handle["matrix"]
        barcodes = np.asarray(matrix["barcodes"][:], dtype=object)
        features = np.asarray(matrix["features"]["name"][:], dtype=object)
        data = matrix["data"][:].astype(np.float32)
        indices = matrix["indices"][:].astype(np.int64)
        indptr = matrix["indptr"][:].astype(np.int64)
    barcodes = np.asarray(
        [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in barcodes
        ]
    )
    features = np.asarray(
        [
            value.decode("utf-8").upper()
            if isinstance(value, bytes)
            else str(value).upper()
            for value in features
        ]
    )
    high_counts = np.zeros(len(features), dtype=np.float64)
    low_counts = np.zeros(len(features), dtype=np.float64)
    # The matrix is genes x spots in CSC form: indptr indexes spots and
    # indices contain gene positions.
    for spot_index, barcode in enumerate(barcodes):
        start, end = indptr[spot_index], indptr[spot_index + 1]
        genes = indices[start:end]
        values = data[start:end]
        if not len(genes):
            continue
        if barcode in high:
            np.add.at(high_counts, genes, values)
        elif barcode in low:
            np.add.at(low_counts, genes, values)
    for gene, high_value, low_value in zip(features, high_counts, low_counts):
        if gene not in wanted:
            continue
        if high_value == 0 and low_value == 0:
            continue
        yield cohort, section, donor, "FISUS_high", gene, float(high_value)
        yield cohort, section, donor, "FISUS_low", gene, float(low_value)
    yield (
        cohort,
        section,
        donor,
        "FISUS_high",
        "__TOTAL__",
        float(high_counts.sum()),
    )
    yield (
        cohort,
        section,
        donor,
        "FISUS_low",
        "__TOTAL__",
        float(low_counts.sum()),
    )


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wanted = wanted_genes()
    groups = load_groups()
    paths = section_paths()
    with gzip.open(OUT, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            ["cohort", "section", "donor", "group", "gene", "count"]
        )
        for key, path in sorted(paths.items()):
            cohort, section = key
            group = groups.get(section)
            if group is None:
                continue
            for row in extract(
                path,
                cohort,
                section,
                str(group["donor"]),
                group["high"],
                group["low"],
                wanted,
            ):
                writer.writerow(row)
            print(cohort, section, flush=True)
    print(OUT)


if __name__ == "__main__":
    main()
