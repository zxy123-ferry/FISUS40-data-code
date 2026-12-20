from __future__ import annotations

import csv
import gzip
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(fr"{os.environ['USERPROFILE']}\Desktop\outputs\advanced_drylab_20261125")
SPATIAL = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\dataset_expansion_20261121"
    r"\spatial_round10"
)
EXTRACTED = SPATIAL / "extracted" / "GSE270678"
SPOT_SCORES = SPATIAL / "analysis" / "GSE270678_spot_scores.tsv"
NEEDED = ROOT / "analysis" / "GSE270678_needed_genes.txt"
OUTPUT = ROOT / "analysis" / "GSE270678_spot_selected_genes.tsv.gz"


def load_sections() -> dict[str, dict[str, object]]:
    sections = {}
    with SPOT_SCORES.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            section = row["section"]
            if section not in sections:
                sections[section] = {
                    "donor": row["donor"],
                    "zone": row["zone"],
                    "total_counts": {},
                }
            sections[section]["total_counts"][int(row["spot"])] = float(
                row["total_counts"]
            )
    return sections


def main() -> None:
    needed = set(NEEDED.read_text(encoding="utf-8").splitlines())
    sections = load_sections()
    files = sorted(EXTRACTED.glob("*_filtered_feature_bc_matrix.h5"))
    if not files:
        raise FileNotFoundError("No GSE270678 h5 matrices found")
    with gzip.open(OUTPUT, "wt", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t")
        writer.writerow(["section", "donor", "spot", "barcode", *sorted(needed)])
        for path in files:
            section = path.name.removesuffix("_filtered_feature_bc_matrix.h5")
            if section not in sections:
                raise KeyError(f"Section missing from spot scores: {section}")
            with h5py.File(path, "r") as handle:
                matrix = handle["matrix"]
                barcodes = [
                    value.decode("utf-8") if isinstance(value, bytes) else str(value)
                    for value in matrix["barcodes"][:]
                ]
                features = [
                    value.decode("utf-8") if isinstance(value, bytes) else str(value)
                    for value in matrix["features"]["name"][:]
                ]
                data = matrix["data"][:].astype(np.float32)
                indices = matrix["indices"][:]
                indptr = matrix["indptr"][:]
                n_cells = len(barcodes)
                columns = np.repeat(
                    np.arange(n_cells, dtype=np.int64), np.diff(indptr)
                )
                selected_names = sorted(needed)
                selected_index = {gene: index for index, gene in enumerate(selected_names)}
                row_to_selected = np.full(len(features), -1, dtype=np.int32)
                for row_index, gene in enumerate(features):
                    if gene in selected_index:
                        row_to_selected[row_index] = selected_index[gene]
                selected_rows = row_to_selected[indices]
                mask = selected_rows >= 0
                output_matrix = np.zeros(
                    (n_cells, len(selected_names)), dtype=np.float32
                )
                np.add.at(
                    output_matrix,
                    (columns[mask], selected_rows[mask]),
                    data[mask],
                )
                total_counts = np.array(
                    [
                        sections[section]["total_counts"].get(spot + 1, np.nan)
                        for spot in range(n_cells)
                    ],
                    dtype=np.float32,
                )
                normalized = np.log1p(
                    output_matrix
                    / np.clip(total_counts[:, None], 1, None)
                    * 1e6
                )
                donor = sections[section]["donor"]
                for spot in range(n_cells):
                    writer.writerow(
                        [
                            section,
                            donor,
                            spot + 1,
                            barcodes[spot],
                            *[
                                f"{value:.6g}"
                                for value in normalized[spot]
                            ],
                        ]
                    )
            print(section, n_cells)
    print(OUTPUT)


if __name__ == "__main__":
    main()
