# Runtime environment and reproducibility notes

## Software expectations

The Python scripts target Python 3.11 or later. Install the declared minimum
package set with:

```bash
python -m pip install -r requirements.txt
```

The primary R figure script targets R 4.6.0 and uses the packages loaded in
`Analysis_Code/common/common.R`. The exact environment in which every public
input was originally downloaded was not logged as a lockfile. The package
therefore distinguishes the recorded dependency set from a frozen computing
environment and preserves the source-data files needed to audit each reported
figure without re-downloading the upstream datasets.

The independent GCA protein projection used Python 3.15.0 with NumPy 2.5.5,
pandas 3.1.1 and SciPy 1.18.1. Its focused pinned environment is
`Analysis_Code/07_protein_projection/requirements_gca_protein.txt`.

## Analysis seeds and model definitions

The clinical-scale analysis metadata record seed `2026120101`, 20,000
permutations and 2,000 bootstrap draws. Random seeds and model definitions for
other stages are recorded in the corresponding scripts and result metadata.
Do not regenerate the FISUS40 manifest: `Manifests/FISUS40_frozen_genes.tsv` is
the locked index used for holdout and spatial testing.

## Input provenance

`Provenance/Table1_dataset_roles.tsv` lists cohort roles and public sources.
`Provenance/DATA_PROVENANCE.md` separates redistributed derived results from
raw inputs governed by GEO, TCGA and cBioPortal terms. The raw matrices are not
redistributed.

## Display-item mapping

`MANIFEST_FIGURE_SCRIPTS.tsv` maps each retained display item to its canonical
script or callable function. Some historical filenames retain `_v32` suffixes
because those files are the scripts used for the locked analysis build; the
suffix indicates build lineage, not a different frozen gene manifest.

## Integrity checks

After extraction on Linux or macOS:

```bash
sha256sum -c Manifests/SHA256SUMS.txt
```

`FILE_INDEX.csv` provides the same integrity information in tabular form and
includes byte sizes.
