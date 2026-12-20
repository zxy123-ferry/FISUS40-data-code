# FISUS40 data and code

This repository accompanies the Cancers manuscript "Scale Calibration of a
Secretory/UPR Readout in Gastric Cancer: A Spatial Omics Secondary Analysis"
prepared for submission to the Special Issue
"Omics-Driven Decoding of Cancer Complexity" in Cancers (MDPI).

The archive supports inspection of the frozen FISUS40 index, derived result
tables, figure source data, statistical analyses, figure-building scripts and
the provenance of public input datasets. The manuscript and its supplementary
figures and tables are not duplicated here.

## Authors

- Qianyue Zheng
- Kailin Deng
- Zijian Wang
- Dongyang Yu
- Heyuan Sun
- Siying Niu
- Xintong Song
- Yang Zhang (corresponding author, yangzhang83@163.com)

## Repository contents

- `Analysis_Code/01_coprimary_and_BDI`: paired G/C co-primary analysis and
  branch-dissociation analyses.
- `Analysis_Code/02_discovery_validation`: residual-K discovery, FISUS40
  construction and freezing, holdout testing and null models.
- `Analysis_Code/03_spatial_and_novelty`: spatial, four-state, compositional,
  paired-transition and transcriptome-wide secondary analyses.
- `Analysis_Code/04_coarsening`: raw-count tissue-coarsening analyses.
- `Analysis_Code/05_clinical_and_scale`: clinical and paired spatial-bulk
  analyses.
- `Analysis_Code/06_figures`: canonical figure-building code.
- `Analysis_Code/07_protein_projection`: independent GCA partial protein
  projection and marker-context analysis.
- `Analysis_Code/common`: shared Python and R helpers.
- `Source_Data`: derived result tables and figure source data.
- `Source_Data/GCA_Protein_Projection`: protein scores, marker source data,
  mapping and analysis results for the independent GCA proteome.
- `Manifests`: the frozen FISUS40 gene list and SHA-256 checksums.
- `Provenance`: dataset roles, source records and input checksums.
- `MANIFEST_FIGURE_SCRIPTS.tsv`: mapping from display items to their canonical
  scripts or callable functions.
- `ENVIRONMENT.md`: recorded runtime expectations, package list, provenance
  conventions and limits of the staged workflow.
- `ZENODO_DEPOSITION_GUIDE.md`: fields and checks for creating a versioned DOI
  when the authors deposit the archive in Zenodo.

## Included and excluded data

The archive contains derived, non-identifiable result tables needed to inspect
the reported analyses. Raw public expression matrices, controlled-access data
and large upstream objects are not redistributed. Obtain them from the source
repositories under their original terms:

- GEO series listed in `Provenance/Table1_dataset_roles.tsv`
- TCGA-STAD through the Genomic Data Commons
- the cBioPortal study `stad_tcga_pub`

The frozen four-state categorical variables, random-null draws, donor-level
summaries, coarsening outputs, clinical models and figure source data are
included as tabular files.

## Frozen index

`Manifests/FISUS40_frozen_genes.tsv` contains the submitted 40-gene manifest.
Its SHA-256 is:

`210408b4c3d7440f0d2263cb23ac012bc9bdb226a4bcc4dfb7fdd70a636081bc`

The manifest was frozen before external holdout testing. The `*_v32` suffix in
some figure-script filenames is retained because those are the exact scripts
used for the locked analysis build.

## Software

The Python analyses require Python 3.11 or later; the archived bytecode was
created with Python 3.15 originally, but bytecode is intentionally excluded.
Install the package list with:

```bash
python -m pip install -r requirements.txt
```

The R figure script requires R 4.6 and the packages loaded by
`Analysis_Code/common/common.R`.

## Reproducing the display items

1. Review `MANIFEST_FIGURE_SCRIPTS.tsv` to identify the canonical script for
   each main or supplementary figure.
2. Create a local configuration from `config.example.json`.
3. Obtain the public inputs listed in `Provenance/Table1_dataset_roles.tsv`.
4. Place derived upstream inputs in a writable local analysis tree. The archived
   scripts preserve the original analysis-stage folder names for traceability.
5. Set `FISUS40_WORKSPACE` to the root of that local analysis tree. If unset,
   scripts that use the workspace default to `~/FISUS40_WORKSPACE`.
6. Review path constants near the top of each script and map the remaining
   fixture locations to the local tree. `PATHS_TO_UPDATE.tsv` records the
   remaining platform-specific constant.

The archive is a staged reproducibility package rather than a one-command
pipeline: several scripts depend on upstream intermediate objects that cannot
be redistributed directly from public repositories. The included `Source_Data`
tables allow the reported numerical results and figures to be audited without
re-running every upstream download and preprocessing step.

## Independent partial protein projection

`Source_Data/GCA_Protein_Projection` contains results and source tables for
the independent gastric cardia adenocarcinoma proteome from Wang et al.,
Communications Biology 2026, doi:10.1038/s42003-026-10792-x (GSA-Human
HRA006640). Thirty-four of the 40 FISUS40 proteins were measured in 128
tumours and 128 matched adjacent non-tumour tissues. The remaining six
protein symbols were not imputed. The primary score is the equal-weight mean
of tumour-wise protein z-scores. `FISUS40_protein_mapping.tsv` records every
included and excluded FISUS40 member.
Exact source checksums, the focused Python environment and the command for
regenerating all GCA results are in
`Source_Data/GCA_Protein_Projection/README_GCA_PROTEIN.md`.

The versioned data and code release is archived on Zenodo at
https://doi.org/10.5281/zenodo.25436959. Use that DOI together with the
associated manuscript when citing the code and derived data. The
`CITATION.cff` file uses the Citation File Format for repository indexing.

## Integrity

`FILE_INDEX.csv` records the relative path, byte size and SHA-256 of every
archived file. `Manifests/SHA256SUMS.txt` contains the corresponding checksum
list. Verify the unpacked archive on Linux or macOS with:

```bash
sha256sum -c Manifests/SHA256SUMS.txt
```

## Licensing and reuse

The authors' original code, derived data and documentation are released under
the Creative Commons Attribution 4.0 International License (CC BY 4.0). See
`LICENSE` and https://creativecommons.org/licenses/by/4.0/legalcode. Public
source datasets remain subject to the separate licenses and terms of GEO,
TCGA, cBioPortal and the originating studies.

## Contact

Yang Zhang  
Department of Gastroenterology  
The First Affiliated Hospital of Heilongjiang University of Chinese Medicine  
No. 26 Heping Road, Xiangfang District, Harbin 150040, Heilongjiang, China  
E-mail: yangzhang83@163.com
