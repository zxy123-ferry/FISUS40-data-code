from pathlib import Path
import argparse
import json

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


parser = argparse.ArgumentParser(
    description="Build the supplementary FISUS40 protein-projection report."
)
parser.add_argument("--results", required=True, type=Path)
parser.add_argument("--outdocx", required=True, type=Path)
args = parser.parse_args()
RESULT = json.loads(args.results.read_text(encoding="utf-8"))
OUT_DOCX = args.outdocx
OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)

NAVY = "1E3D86"
TEAL = "0E8388"
GRAY = "666666"
LIGHT = "EAF1F8"


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell(cell, text, bold=False, color=None, size=8.5):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.name = "Arial"
    run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


doc = Document()
section = doc.sections[0]
section.top_margin = Inches(0.65)
section.bottom_margin = Inches(0.65)
section.left_margin = Inches(0.7)
section.right_margin = Inches(0.7)

styles = doc.styles
normal = styles["Normal"]
normal.font.name = "Arial"
normal.font.size = Pt(10)
normal.paragraph_format.space_after = Pt(5)
normal.paragraph_format.line_spacing = 1.08

heading = styles["Heading 1"]
heading.font.name = "Arial"
heading.font.size = Pt(12)
heading.font.color.rgb = RGBColor.from_string(NAVY)
heading.paragraph_format.space_before = Pt(10)
heading.paragraph_format.space_after = Pt(4)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.LEFT
r = p.add_run("Independent partial protein projection of FISUS40")
r.bold = True
r.font.name = "Arial"
r.font.size = Pt(17)
r.font.color.rgb = RGBColor.from_string(NAVY)

p = doc.add_paragraph()
r = p.add_run(
    "Gastric cardia adenocarcinoma proteome, 128 tumours and 128 matched "
    "adjacent non-tumour tissues"
)
r.font.name = "Arial"
r.font.size = Pt(10.5)
r.font.color.rgb = RGBColor.from_string(GRAY)

doc.add_heading("Data source and scope", level=1)
doc.add_paragraph(
    "The analysis used Supplementary Data 2 of Wang et al., Communications Biology "
    "2026, doi:10.1038/s42003-026-10792-x (GSA-Human HRA006640). The matrix contains "
    "4,928 protein symbols across 128 tumours and 128 matched adjacent non-tumour "
    "tissues. The 34 detected FISUS40 proteins were standardised across tumours and "
    "averaged with equal weight. No missing FISUS40 protein was replaced or zero-filled."
)

coverage = RESULT["fisus40_coverage"]
doc.add_paragraph(
    f"Coverage was {coverage['covered']}/{coverage['total']} proteins "
    f"({coverage['fraction']:.0%}). Missing proteins were "
    + ", ".join(coverage["missing_genes_no_imputation"])
    + ". All 128 tumours contained values for all 34 retained proteins; one value "
    "(TUBB2A in T25) was exactly zero and was retained in the primary projection."
)

doc.add_heading("Primary results", level=1)
corr = RESULT["tumor_marker_correlations"]
paired = RESULT["tumor_normal"]


def pq(name):
    item = corr[name]
    return f"{item['p']:.2e}; q={item['fdr_bh']:.2e}"

table = doc.add_table(rows=1, cols=5)
table.alignment = WD_TABLE_ALIGNMENT.CENTER
table.style = "Table Grid"
headers = ["Comparison", "Estimate", "95% CI", "P value; BH q", "Protein markers"]
for i, text in enumerate(headers):
    set_cell(table.rows[0].cells[i], text, bold=True, color="FFFFFF")
    shade(table.rows[0].cells[i], NAVY)
repeat_header(table.rows[0])

rows = [
    (
        "Tumour minus matched NAT",
        f"mean {paired['mean_paired_difference']:.3f}",
        f"{paired['mean_difference_boot_95ci'][0]:.3f} to {paired['mean_difference_boot_95ci'][1]:.3f}",
        f"{paired['wilcoxon_p']:.2e}",
        "34-protein partial projection",
    ),
    (
        "Epithelial score",
        f"rho {corr['epithelial']['rho']:.3f}",
        f"{corr['epithelial']['ci95'][0]:.3f} to {corr['epithelial']['ci95'][1]:.3f}",
        pq("epithelial"),
        "EPCAM, CDH1, KRT18",
    ),
    (
        "Fibroblast/stroma score",
        f"rho {corr['fibroblast_stroma']['rho']:.3f}",
        f"{corr['fibroblast_stroma']['ci95'][0]:.3f} to {corr['fibroblast_stroma']['ci95'][1]:.3f}",
        pq("fibroblast_stroma"),
        "COL1A1, COL1A2, COL3A1, DCN, LUM, VIM, FN1",
    ),
    (
        "Immune score",
        f"rho {corr['immune']['rho']:.3f}",
        f"{corr['immune']['ci95'][0]:.3f} to {corr['immune']['ci95'][1]:.3f}",
        f"{corr['immune']['p']:.3f}; q={corr['immune']['fdr_bh']:.3f}",
        "PTPRC, LYZ, C1QB",
    ),
    (
        "Myeloid score",
        f"rho {corr['myeloid']['rho']:.3f}",
        f"{corr['myeloid']['ci95'][0]:.3f} to {corr['myeloid']['ci95'][1]:.3f}",
        f"{corr['myeloid']['p']:.3f}; q={corr['myeloid']['fdr_bh']:.3f}",
        "LYZ, ITGAM, CD14, FCER1G",
    ),
    (
        "Glycolysis score",
        f"rho {corr['glycolysis']['rho']:.3f}",
        f"{corr['glycolysis']['ci95'][0]:.3f} to {corr['glycolysis']['ci95'][1]:.3f}",
        f"{corr['glycolysis']['p']:.3f}; q={corr['glycolysis']['fdr_bh']:.3f}",
        "11 measured glycolysis proteins",
    ),
    (
        "Cell-cycle score",
        f"rho {corr['cell_cycle']['rho']:.3f}",
        f"{corr['cell_cycle']['ci95'][0]:.3f} to {corr['cell_cycle']['ci95'][1]:.3f}",
        pq("cell_cycle"),
        "PCNA, TOP2A, CDK1",
    ),
    (
        "Epithelial-compartment balance",
        f"rho {corr['epithelial_stromal_immune_balance']['rho']:.3f}",
        f"{corr['epithelial_stromal_immune_balance']['ci95'][0]:.3f} to {corr['epithelial_stromal_immune_balance']['ci95'][1]:.3f}",
        pq("epithelial_stromal_immune_balance"),
        "epithelial - 0.5 x (fibroblast + immune)",
    ),
]

for ridx, values in enumerate(rows, start=1):
    cells = table.add_row().cells
    for cidx, text in enumerate(values):
        set_cell(cells[cidx], text, size=8.2)
        if ridx % 2 == 0:
            shade(cells[cidx], LIGHT)

p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(4)
r = p.add_run(
    "Spearman correlations use 128 tumours; confidence intervals use Fisher z. "
    "The tumour-normal comparison is paired by patient ID and uses a two-sided "
    "Wilcoxon test and 5,000-replicate bootstrap."
)
r.italic = True
r.font.name = "Arial"
r.font.size = Pt(8)
r.font.color.rgb = RGBColor.from_string(GRAY)

doc.add_heading("Sensitivity and interpretation", level=1)
doc.add_paragraph(
    "Removing the only zero-valued protein (TUBB2A; 33 proteins) or the only affected "
    "sample (T25; 127 samples) changed the epithelial and fibroblast correlations by "
    "no more than 0.013 and retained the positive cell-cycle association "
    "(rho 0.431 and 0.419, respectively)."
)
doc.add_paragraph(
    "Across all 34 leave-one-protein-out fits, correlations remained within 0.512-0.545 "
    "for epithelium, -0.578 to -0.541 for fibroblast/stroma and 0.404-0.445 for cell cycle."
)
doc.add_paragraph(
    "The partial protein projection therefore supports a strong epithelial-cell-cycle "
    "context and marked fibroblast-composition dependence. It does not reproduce the "
    "G-weighted glycolysis association observed in the discovery RNA cohorts "
    "(rho -0.133; 95% CI -0.299 to 0.042). RNA and protein abundance need not agree, "
    "and this cohort represents gastric cardia adenocarcinoma. The analysis is a "
    "partial protein projection, not a complete functional or clinical validation."
)

doc.add_heading("Reproducibility", level=1)
doc.add_paragraph(
    "Scores, marker summaries, the analysis script, JSON results and source tables are "
    "included in Supplementary Data and Code V43 under "
    "Source_Data/GCA_Protein_Projection and Analysis_Code/07_protein_projection. "
    "Missing FISUS40 members were not inferred; the primary score uses only the 34 "
    "proteins reported in the source matrix."
)

doc.core_properties.title = "Independent partial protein projection of FISUS40"
doc.core_properties.subject = "Supplementary protein-level context analysis"
doc.core_properties.author = "Qianyue Zheng; Yang Zhang"
doc.save(OUT_DOCX)
print(OUT_DOCX)
