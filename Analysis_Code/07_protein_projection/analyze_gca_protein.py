from pathlib import Path
from zipfile import ZipFile
import argparse
import json
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy import stats


parser = argparse.ArgumentParser(
    description="Compute the independent partial FISUS40 protein projection."
)
parser.add_argument(
    "--protein-xlsx",
    required=True,
    type=Path,
    help="Supplementary Data 2.xlsx from doi:10.1038/s42003-026-10792-x.",
)
parser.add_argument(
    "--manifest",
    required=True,
    type=Path,
    help="FISUS40_frozen_genes.tsv manifest.",
)
parser.add_argument(
    "--outdir",
    required=True,
    type=Path,
    help="Directory for result JSON, score TSV and marker source-data TSV.",
)
args = parser.parse_args()
ROOT = args.outdir
ROOT.mkdir(parents=True, exist_ok=True)
PROTEIN_XLSX = args.protein_xlsx
MANIFEST = args.manifest
NS = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_xlsx(path):
    with ZipFile(path) as zf:
        shared = []
        root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        for si in root.findall("a:si", NS):
            shared.append("".join(t.text or "" for t in si.findall(".//a:t", NS)))
        root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows = []
        for row in root.findall(".//a:sheetData/a:row", NS):
            values = {}
            for cell in row.findall("a:c", NS):
                col = re.match(r"[A-Z]+", cell.attrib["r"]).group(0)
                raw = cell.find("a:v", NS)
                raw = raw.text if raw is not None else ""
                if cell.attrib.get("t") == "s" and raw:
                    raw = shared[int(raw)]
                values[col] = raw
            rows.append(values)
    header = rows[0]
    cols = list(header.values())
    data = []
    for row in rows[1:]:
        data.append([row.get(col, "") for col in header])
    return pd.DataFrame(data, columns=cols)


def fisher_ci(rho, n, z=1.96):
    if not np.isfinite(rho) or abs(rho) >= 1:
        return (np.nan, np.nan)
    zr = np.arctanh(rho)
    se = 1 / np.sqrt(n - 3)
    return tuple(np.tanh([zr - z * se, zr + z * se]))


def boot_ci(values, statistic=np.mean, n_boot=5000, seed=20261219):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True)
    estimates = np.apply_along_axis(statistic, 1, draws)
    return np.quantile(estimates, [0.025, 0.975])


df = read_xlsx(PROTEIN_XLSX)
gene_col = df.columns[0]
df[gene_col] = df[gene_col].astype(str).str.strip().str.upper()
df = df[df[gene_col] != ""]

# Duplicate protein symbols, if any, are summarized deterministically by median.
numeric_cols = [c for c in df.columns if c != gene_col]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df[gene_col] = df[gene_col].replace(
    {
        "HIST1H4A": "H4C1",
    }
)
if df[gene_col].duplicated().any():
    df = df.groupby(gene_col, as_index=False)[numeric_cols].median()
df = df.set_index(gene_col)

tumor_cols = [c for c in numeric_cols if re.fullmatch(r"T\d+", c)]
nat_cols = [c for c in numeric_cols if re.fullmatch(r"NAT\d+", c)]

with MANIFEST.open() as handle:
    next(handle)
    fisus = [line.split("\t")[3].strip().upper() for line in handle if line.strip()]

covered = [g for g in fisus if g in df.index]
missing = [g for g in fisus if g not in df.index]

proteins = df.loc[covered, tumor_cols].astype(float)
n_complete = int(proteins.notna().all(axis=0).sum())
n_nonpositive = int((proteins <= 0).sum().sum())
nonpositive_locations = [
    {"protein": protein, "sample": sample, "value": float(value)}
    for (protein, sample), value in proteins.stack().items()
    if value <= 0
]

# Standardize each measured protein across tumours, then average with equal weight.
means = proteins.mean(axis=1)
sds = proteins.std(axis=1, ddof=1)
z = proteins.sub(means, axis=0).div(sds, axis=0)
partial_fisus = z.mean(axis=0)

# Apply the same tumour-trained protein standardisation to paired NAT samples.
nat_proteins = df.loc[covered, nat_cols].astype(float)
nat_z = nat_proteins.sub(means, axis=0).div(sds, axis=0)
nat_partial = nat_z.mean(axis=0)
nat_partial.index = [int(c.replace("NAT", "")) for c in nat_partial.index]
partial_fisus.index = [int(c.replace("T", "")) for c in partial_fisus.index]

paired_ids = sorted(set(partial_fisus.index) & set(nat_partial.index))
tumor_paired = partial_fisus.loc[paired_ids]
normal_paired = nat_partial.loc[paired_ids]
paired_diff = tumor_paired.to_numpy() - normal_paired.to_numpy()
wilcoxon = stats.wilcoxon(paired_diff)
paired_summary = {
    "n_pairs": len(paired_ids),
    "tumor_median": float(tumor_paired.median()),
    "normal_median": float(normal_paired.median()),
    "median_paired_difference": float(np.median(paired_diff)),
    "mean_paired_difference": float(np.mean(paired_diff)),
    "mean_difference_boot_95ci": [float(x) for x in boot_ci(paired_diff)],
    "wilcoxon_p": float(wilcoxon.pvalue),
    "tumor_gt_normal": int((paired_diff > 0).sum()),
}

marker_panels = {
    "epithelial": ["EPCAM", "CDH1", "KRT7", "KRT8", "KRT18", "KRT19"],
    "fibroblast_stroma": [
        "COL1A1",
        "COL1A2",
        "COL3A1",
        "DCN",
        "LUM",
        "VIM",
        "FN1",
        "POSTN",
    ],
    "immune": [
        "PTPRC",
        "CD3D",
        "CD3E",
        "CD3G",
        "CD8A",
        "MS4A1",
        "CD79A",
        "CD68",
        "LYZ",
        "C1QB",
    ],
    "myeloid": [
        "CD68",
        "LYZ",
        "CSF1R",
        "ITGAM",
        "CD14",
        "FCER1G",
        "TYROBP",
    ],
    "glycolysis": [
        "GAPDH",
        "ENO1",
        "PKM",
        "LDHA",
        "ALDOA",
        "PGK1",
        "TPI1",
        "SLC2A1",
        "HK2",
        "PFKL",
        "PFKP",
    ],
    "cell_cycle": [
        "MKI67",
        "PCNA",
        "TOP2A",
        "CDK1",
        "CCNB1",
        "CCNA2",
        "BUB1",
        "AURKA",
        "AURKB",
        "CDC20",
        "PLK1",
    ],
}

marker_scores = {}
panel_coverage = {}
for panel, genes in marker_panels.items():
    present = [g for g in genes if g in df.index]
    panel_coverage[panel] = present
    values = df.loc[present, tumor_cols].astype(float)
    panel_z = values.sub(values.mean(axis=1), axis=0).div(
        values.std(axis=1, ddof=1), axis=0
    )
    score = panel_z.mean(axis=0)
    score.index = [int(c.replace("T", "")) for c in score.index]
    marker_scores[panel] = score

correlations = {}
for panel, score in marker_scores.items():
    common = partial_fisus.index.intersection(score.index)
    rho, p = stats.spearmanr(partial_fisus.loc[common], score.loc[common])
    ci = fisher_ci(float(rho), len(common))
    correlations[panel] = {
        "rho": float(rho),
        "p": float(p),
        "ci95": [float(ci[0]), float(ci[1])],
        "n": len(common),
        "proteins": panel_coverage[panel],
    }

# Purity-related compartment balance: high epithelial relative to fibro/immune.
balance = marker_scores["epithelial"] - 0.5 * (
    marker_scores["fibroblast_stroma"] + marker_scores["immune"]
)
common = partial_fisus.index.intersection(balance.index)
rho, p = stats.spearmanr(partial_fisus.loc[common], balance.loc[common])
ci = fisher_ci(float(rho), len(common))
correlations["epithelial_stromal_immune_balance"] = {
    "rho": float(rho),
    "p": float(p),
    "ci95": [float(ci[0]), float(ci[1])],
    "n": len(common),
    "definition": "epithelial - 0.5*(fibroblast_stroma + immune)",
}

fdr_family = [
    "epithelial",
    "fibroblast_stroma",
    "immune",
    "myeloid",
    "glycolysis",
    "cell_cycle",
    "epithelial_stromal_immune_balance",
]
fdr_values = stats.false_discovery_control(
    [correlations[name]["p"] for name in fdr_family], method="bh"
)
for name, q_value in zip(fdr_family, fdr_values):
    correlations[name]["fdr_bh"] = float(q_value)

def panel_corr(score, panel):
    common = score.index.intersection(marker_scores[panel].index)
    rho, p = stats.spearmanr(score.loc[common], marker_scores[panel].loc[common])
    ci = fisher_ci(float(rho), len(common))
    return {
        "rho": float(rho),
        "p": float(p),
        "ci95": [float(ci[0]), float(ci[1])],
        "n": len(common),
    }


# Sensitivity 1: drop the only nonpositive value at the protein level.
genes_no_tubb2a = [g for g in covered if g != "TUBB2A"]
p33 = df.loc[genes_no_tubb2a, tumor_cols].astype(float)
z33 = p33.sub(p33.mean(axis=1), axis=0).div(p33.std(axis=1, ddof=1), axis=0)
score_no_tubb2a = z33.mean(axis=0)
score_no_tubb2a.index = [int(c.replace("T", "")) for c in score_no_tubb2a.index]

# Sensitivity 2: drop T25, which contains the single zero value.
p34_clean = proteins.drop(columns=["T25"])
z34_clean = p34_clean.sub(p34_clean.mean(axis=1), axis=0).div(
    p34_clean.std(axis=1, ddof=1), axis=0
)
score_no_t25 = z34_clean.mean(axis=0)
score_no_t25.index = [int(c.replace("T", "")) for c in score_no_t25.index]

sensitivity = {
    "exclude_TUBB2A_33_proteins": {
        panel: panel_corr(score_no_tubb2a, panel)
        for panel in ["epithelial", "fibroblast_stroma", "glycolysis", "cell_cycle"]
    },
    "exclude_sample_T25_127_samples": {
        panel: panel_corr(score_no_t25, panel)
        for panel in ["epithelial", "fibroblast_stroma", "glycolysis", "cell_cycle"]
    },
}

leave_one_out_values = {
    "epithelial": [],
    "fibroblast_stroma": [],
    "glycolysis": [],
    "cell_cycle": [],
}
for omitted_protein in covered:
    loo_score = z.drop(index=omitted_protein).mean(axis=0)
    loo_score.index = [int(c.replace("T", "")) for c in loo_score.index]
    for panel in leave_one_out_values:
        leave_one_out_values[panel].append(
            panel_corr(loo_score, panel)["rho"]
        )
sensitivity["leave_one_protein_out_ranges"] = {
    panel: {
        "min_rho": float(min(values)),
        "max_rho": float(max(values)),
        "n_fits": len(values),
    }
    for panel, values in leave_one_out_values.items()
}

# Standardized multivariable linear model for glycolytic and cell-cycle protein modules.
X = pd.DataFrame(
    {
        "epithelial": marker_scores["epithelial"],
        "fibroblast_stroma": marker_scores["fibroblast_stroma"],
        "immune": marker_scores["immune"],
        "glycolysis": marker_scores["glycolysis"],
        "cell_cycle": marker_scores["cell_cycle"],
    }
).loc[partial_fisus.index]
y = partial_fisus.loc[X.index]
design = np.column_stack([np.ones(len(X)), X.to_numpy()])
coef, _, _, _ = np.linalg.lstsq(design, y.to_numpy(), rcond=None)
resid = y.to_numpy() - design @ coef
dof = len(y) - design.shape[1]
mse = np.sum(resid**2) / dof
cov = mse * np.linalg.inv(design.T @ design)
se = np.sqrt(np.diag(cov))
tvals = coef / se
pvals = 2 * stats.t.sf(np.abs(tvals), dof)
model_terms = ["intercept"] + list(X.columns)
model = {
    name: {
        "beta": float(beta),
        "se": float(se_),
        "p": float(p_),
    }
    for name, beta, se_, p_ in zip(model_terms, coef, se, pvals)
}
r2 = 1 - np.sum(resid**2) / np.sum((y.to_numpy() - y.mean()) ** 2)
model["r2"] = float(r2)

out = {
    "source": {
        "doi": "10.1038/s42003-026-10792-x",
        "accession": "HRA006640",
        "protein_matrix": "Supplementary Data 2.xlsx",
        "protein_rows_after_symbol_summary": int(len(df)),
        "tumor_samples": int(len(tumor_cols)),
        "normal_samples": int(len(nat_cols)),
    },
    "fisus40_coverage": {
        "covered": len(covered),
        "total": len(fisus),
        "fraction": len(covered) / len(fisus),
        "covered_genes": covered,
        "missing_genes_no_imputation": missing,
        "complete_tumor_samples_for_covered_proteins": n_complete,
        "nonpositive_values": n_nonpositive,
        "nonpositive_locations": nonpositive_locations,
    },
    "tumor_normal": paired_summary,
    "tumor_marker_correlations": correlations,
    "sensitivity": sensitivity,
    "multivariable_model": model,
    "scoring": {
        "primary": "equal-weight mean of tumour-standardised protein z-scores",
        "sensitivity": "paired NAT uses the same tumour means and SDs",
    },
}

out_json = ROOT / "GCA_FISUS40_partial_protein_results.json"
out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")

score_table = pd.DataFrame(
    {
        "sample_id": partial_fisus.index,
        "partial_FISUS40_protein": partial_fisus.to_numpy(),
    }
).sort_values("sample_id")
score_table.to_csv(ROOT / "GCA_FISUS40_partial_protein_scores.tsv", sep="\t", index=False)

full_table = pd.DataFrame(
    {
        "sample_id": partial_fisus.index,
        "partial_FISUS40_protein": partial_fisus.to_numpy(),
        "matched_normal_partial_FISUS40_protein": [
            float(nat_partial.loc[i]) for i in partial_fisus.index
        ],
        "epithelial_protein": marker_scores["epithelial"].loc[partial_fisus.index].to_numpy(),
        "fibroblast_stroma_protein": marker_scores["fibroblast_stroma"]
        .loc[partial_fisus.index]
        .to_numpy(),
        "immune_protein": marker_scores["immune"].loc[partial_fisus.index].to_numpy(),
        "myeloid_protein": marker_scores["myeloid"].loc[partial_fisus.index].to_numpy(),
        "glycolysis_protein": marker_scores["glycolysis"].loc[partial_fisus.index].to_numpy(),
        "cell_cycle_protein": marker_scores["cell_cycle"].loc[partial_fisus.index].to_numpy(),
    }
).sort_values("sample_id")
full_table.to_csv(
    ROOT / "GCA_FISUS40_partial_protein_source_data.tsv", sep="\t", index=False
)
print(json.dumps(out, indent=2))
