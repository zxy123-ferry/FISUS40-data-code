"""Shared utilities for the gastric coupling manuscript analyses."""

from __future__ import annotations

from collections import defaultdict
import gzip
from io import StringIO
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ANNOTATIONS = RAW / "platforms"
HALLMARK_PATH = RAW / "MSigDB_Hallmark_2020.gmt"

S_GENES = {
    "MCM5", "PCNA", "TYMS", "FEN1", "MCM2", "MCM4", "RRM1", "UHRF1",
    "MCM6", "CDCA7", "DTL", "UBE2T", "UNG", "GINS2", "MCM7", "POLD3",
    "CDCA4", "ZWINT", "CHAF1B", "HELLS", "RFC2", "RPA2", "NASP",
    "RAD51AP1", "GMNN", "WDR76", "SLBP", "CCNE2", "UBR7", "ATAD2",
    "RMRP", "CDCA7L", "TIPIN", "E2F8", "MSH2", "EXO1", "CCNE1",
    "DSCC1", "CENPU", "ALYREF", "GINS3", "MCM3", "GINS1", "PRIM1",
    "POLA1", "POLA2", "PRIM2", "CKS1B", "CKS2", "NME1", "GINS4",
    "POLE", "POLD1", "MCM10",
}

SEURAT_G2M = {
    "ANLN", "ANP32E", "AURKA", "AURKB", "BIRC5", "BUB1", "BUB1B",
    "CCNA2", "CCNB1", "CCNB2", "CDC20", "CDC25C", "CDCA3", "CDCA8",
    "CDK1", "CENPA", "CENPE", "CENPF", "CKAP2", "CKAP2L", "CKAP5",
    "CKS1B", "CKS2", "CTCF", "DLGAP5", "ECT2", "EZH2", "FAM64A",
    "G2E3", "GAS2L3", "GTSE1", "HJURP", "HMMR", "KIF11", "KIF14",
    "KIF15", "KIF20B", "KIF23", "KIF2C", "LBR", "MKI67", "NCAPD2",
    "NDC80", "NEK2", "NUF2", "PBK", "PLK1", "PMF1", "PRC1",
    "PSRC1", "RACGAP1", "SMC4", "TACC3", "TOP2A", "TPX2", "TTK",
    "UBE2C", "USP22",
}

POSITIVE_CONTROLS = {
    "glycolysis": ["HK2", "PFKFB3", "PKM", "LDHA", "SLC2A1"],
    "cell_cycle": ["MKI67", "CCNB1", "CDK1", "E2F1", "PCNA"],
}

STAGE_ORDER = {"L0": 0, "L1": 1, "L2": 2, "L3": 3}


def read_gmt(path: Path = HALLMARK_PATH) -> dict[str, list[str]]:
    gene_sets = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) > 2:
                gene_sets[fields[0]] = [
                    gene.strip().upper() for gene in fields[2:] if gene.strip()
                ]
    gene_sets["G1_S"] = sorted(S_GENES)
    gene_sets["G2_M"] = sorted(set(gene_sets["G2-M Checkpoint"]) | SEURAT_G2M)
    gene_sets["CELL_CYCLE"] = sorted(
        set(gene_sets["G1_S"])
        | set(gene_sets["G2_M"])
        | set(gene_sets["E2F Targets"])
    )
    return gene_sets


def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open(encoding="utf-8", errors="replace")


def read_series_matrix(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata_lines = []
    table_lines = []
    in_table = False
    with _open_text(path) as handle:
        for line in handle:
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if in_table:
                table_lines.append(line)
            elif line.startswith(("!Sample_", "!Series_")):
                metadata_lines.append(line.rstrip("\n"))

    matrix = pd.read_csv(
        StringIO("".join(table_lines)),
        sep="\t",
        index_col=0,
        low_memory=False,
    )
    matrix = matrix.apply(pd.to_numeric, errors="coerce")
    matrix.index = matrix.index.astype(str)

    columns: dict[str, list[list[str]]] = defaultdict(list)
    samples = []
    for line in metadata_lines:
        fields = [field.strip('"') for field in line.split("\t")]
        key = fields[0].lstrip("!")
        values = fields[1:]
        if key.startswith("Sample_"):
            columns[key].append(values)
        if key == "Sample_geo_accession":
            samples = values
    if not samples:
        samples = matrix.columns.astype(str).tolist()

    metadata = pd.DataFrame(index=samples)
    for key, groups in columns.items():
        for index, values in enumerate(groups, start=1):
            if len(values) != len(samples):
                continue
            name = key if index == 1 else f"{key}::{index}"
            metadata[name] = values
    return matrix, metadata


def read_platform_mapping(path: Path) -> pd.Series:
    if path.suffix == ".tsv":
        table = pd.read_csv(path, sep="\t", index_col=0)
        return table.iloc[:, 0].dropna().astype(str).str.upper()
    header = None
    rows = []
    in_table = False
    with _open_text(path) as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line == "!platform_table_begin":
                in_table = True
                continue
            if line == "!platform_table_end":
                break
            if not in_table:
                continue
            fields = line.split("\t")
            if header is None:
                header = fields
                continue
            rows.append(fields)
    if header is None:
        raise ValueError(f"No platform table found in {path}")
    table = pd.DataFrame(rows, columns=header)
    id_column = next(
        (column for column in ("ID", "ID_REF", "Probe Set ID") if column in table),
        table.columns[0],
    )
    symbol_column = next(
        (
            column
            for column in (
                "Gene symbol",
                "GENE_SYMBOL",
                "Gene Symbol",
                "Symbol",
                "Gene Symbol(s)",
            )
            if column in table
        ),
        None,
    )
    if symbol_column is None:
        return pd.Series(dtype=str, name="gene_symbol")

    def clean_symbol(value: str) -> str | None:
        text = str(value).strip()
        if not text or text in {"---", "NA", "nan"}:
            return None
        text = re.split(r"\s*///\s*|\s*//\s*", text)[0].strip()
        return text.upper() if re.fullmatch(r"[A-Za-z0-9_.-]+", text) else None

    mapping = pd.Series(
        [clean_symbol(value) for value in table[symbol_column]],
        index=table[id_column].astype(str),
        name="gene_symbol",
    ).dropna()
    return mapping[~mapping.index.duplicated(keep="first")]


def collapse_to_genes(
    matrix: pd.DataFrame,
    mapping: pd.Series | None = None,
) -> pd.DataFrame:
    if mapping is not None:
        common = matrix.index.intersection(mapping.index)
        matrix = matrix.loc[common].copy()
        matrix.index = mapping.loc[matrix.index].to_numpy()
    else:
        candidate = str(matrix.index[0])
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{1,20}", candidate):
            raise ValueError("Matrix index is not gene symbols and no mapping supplied")
        matrix.index = matrix.index.str.upper()
    matrix = matrix.replace([np.inf, -np.inf], np.nan)
    matrix = matrix.dropna(how="all")
    if matrix.isna().any().any():
        matrix = matrix.apply(
            lambda row: row.fillna(row.median()), axis=1
        )
    matrix = matrix.groupby(level=0).mean()
    return matrix


def zscore_rows(matrix: pd.DataFrame) -> pd.DataFrame:
    centered = matrix.sub(matrix.mean(axis=1), axis=0)
    scaled = centered.div(matrix.std(axis=1).replace(0, np.nan), axis=0)
    return scaled.fillna(0)


def module_score(
    expression_z: pd.DataFrame,
    genes: list[str],
    min_genes: int = 5,
) -> tuple[pd.Series, list[str]]:
    present = [gene for gene in genes if gene in expression_z.index]
    if len(present) < min_genes:
        raise ValueError(
            f"Only {len(present)} of {len(genes)} genes are present"
        )
    return expression_z.loc[present].mean(axis=0), present


def stage_from_text(text: str) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return None
    value = text.lower()
    if any(
        key in value
        for key in (
            "early gastric",
            "early-stage",
            "egc",
        )
    ):
        return "L3"
    if any(
        key in value
        for key in (
            "dysplasia",
            "low-grade",
            "high-grade",
            "lgin",
            "hgin",
            "intraepithelial neoplasia",
            "intraepithelial",
        )
    ):
        return "L2"
    if any(
        key in value
        for key in (
            "intestinal metaplasia",
            "metaplasia",
            "cag+im",
            "cim",
            "iim",
        )
    ) and not any(key in value for key in ("iim-gc", "cim-gc")):
        return "L1"
    if any(
        key in value
        for key in (
            "normal",
            "healthy",
            "non-atrophic",
            "chronic gastritis",
            "inflammation",
            "multi-focal atrophic",
            "chronic atrophic",
            "gastritis",
            "control",
        )
    ) and not any(key in value for key in ("iim-gc", "cim-gc")):
        return "L0"
    return None


def extract_characteristic(
    metadata: pd.DataFrame,
    contains: str,
) -> pd.Series:
    token = contains.lower().rstrip(":")
    for column in metadata.columns:
        values = metadata[column].astype(str)
        lowered = values.str.lower()
        key = lowered.str.contains(f"{token}:", regex=False)
        if key.any():
            extracted = values.str.split(":", n=1).str[-1].str.strip()
            if extracted.nunique() > 1:
                return extracted
    for column in metadata.columns:
        values = metadata[column].astype(str)
        key = values.str.lower().str.contains(token, regex=False)
        if key.any():
            return values
    return pd.Series(index=metadata.index, dtype=object)


def dataset_labels(accession: str, metadata: pd.DataFrame) -> pd.DataFrame:
    labels = pd.DataFrame(index=metadata.index)
    title = metadata.get("Sample_title", pd.Series("", index=metadata.index))
    source = metadata.get(
        "Sample_source_name_ch1", pd.Series("", index=metadata.index)
    )
    labels["title"] = title
    labels["source"] = source

    if accession == "GSE55696":
        raw = extract_characteristic(metadata, "disease state")
    elif accession == "GSE130823":
        raw = title.str.split(":", n=1).str[-1].str.strip()
    elif accession == "GSE83389":
        raw = source
    elif accession == "GSE69144":
        raw = extract_characteristic(metadata, "disease state")
        labels["subject"] = extract_characteristic(metadata, "subject")
        labels["timepoint"] = np.where(
            title.str.contains("Baseline", case=False), "baseline", "followup"
        )
        labels["outcome"] = title.str.extract(
            r"(NoChange|Regression|Progression)", expand=False
        )
    elif accession == "GSE78523":
        raw = extract_characteristic(metadata, "status")
    elif accession == "GSE87666":
        raw = extract_characteristic(metadata, "pathological stage")
    elif accession == "GSE164166":
        raw = extract_characteristic(metadata, "tissue type")
    elif accession == "GSE134520":
        raw = extract_characteristic(metadata, "pathological lesions")
    elif accession == "GSE60662":
        raw = source
    elif accession == "GSE5081":
        raw = extract_characteristic(metadata, "Tissue")
    elif accession == "GSE54129":
        raw = extract_characteristic(metadata, "tissue")
    else:
        raw = source
    labels["raw_label"] = raw.astype(str).str.strip()
    if accession == "GSE83389":
        labels["raw_label"] = labels["raw_label"].replace(
            {
                "MAG_Gastric tissue RNA": "Multi-Focal Atrophic Gastritis",
                "IM_Gastric tissue RNA": "Intestinal Metaplasia",
                "Dysplasia_Gastric tissue RNA": "Dysplasia",
            }
        )
    if accession == "GSE130823":
        labels["raw_label"] = labels["raw_label"].str.replace(
            "IntestinalGastricCancer", "EGC", regex=False
        )
    labels["stage"] = labels["raw_label"].map(stage_from_text)
    return labels


def cohen_d(group_a: np.ndarray, group_b: np.ndarray) -> float:
    group_a = np.asarray(group_a, dtype=float)
    group_b = np.asarray(group_b, dtype=float)
    n_a, n_b = len(group_a), len(group_b)
    if n_a < 2 or n_b < 2:
        return np.nan
    pooled = np.sqrt(
        ((n_a - 1) * np.var(group_a, ddof=1)
         + (n_b - 1) * np.var(group_b, ddof=1))
        / (n_a + n_b - 2)
    )
    return float((np.mean(group_b) - np.mean(group_a)) / pooled) if pooled else np.nan


def safe_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return np.nan
    return float(roc_auc_score(y_true, score))


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    result = np.full_like(p_values, np.nan)
    valid = np.isfinite(p_values)
    p = p_values[valid]
    if not len(p):
        return result
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    temp = np.empty_like(adjusted)
    temp[order] = np.minimum(adjusted, 1.0)
    result[valid] = temp
    return result


def welch_table(expression: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    groups = sorted(labels.dropna().unique())
    rows = []
    for gene, values in expression.iterrows():
        stat, p_value = stats.f_oneway(
            *[
                values[labels == group].to_numpy()
                for group in groups
                if (labels == group).sum() >= 2
            ]
        )
        rows.append((gene, float(stat), float(p_value)))
    table = pd.DataFrame(rows, columns=["gene", "F", "p_value"]).set_index("gene")
    table["fdr"] = bh_fdr(table["p_value"].to_numpy())
    return table.sort_values("p_value")


def save_table(frame: pd.DataFrame, name: str, index: bool = True) -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    frame.to_csv(PROCESSED / name, sep="\t", index=index)
