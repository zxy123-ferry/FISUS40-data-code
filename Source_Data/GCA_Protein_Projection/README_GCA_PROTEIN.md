# Independent partial FISUS40 protein projection

## Source

The input is Supplementary Data 2 from:

Wang, L.-D.; Xing, P.; Zhao, X.-K.; Song, X.; Wei, M.-X.; You, D.; Lei,
L.-L.; Xu, R.-H.; Wang, R.; Ma, L.; et al. Multi-omics profiling reveals
gene signatures and therapeutic targets in HER2-guided gastric cardia
adenocarcinoma patients. Communications Biology 2026, 9, 1605.
https://doi.org/10.1038/s42003-026-10792-x

The study deposited human sequence data under GSA-Human accession HRA006640.
This archive redistributes derived FISUS40 scores and marker summaries, not
the complete source protein matrix.

Source supplementary archive:

https://static-content.springer.com/esm/art%3A10.1038%2Fs42003-026-10792-x/MediaObjects/42003_2026_10792_MOESM4_ESM.zip

SHA-256:

- supplementary archive: `18ccb4a4b54c1c08e5ef581cc77b1cb85d9520ceeda0ec819ca6028c0101dc37`
- `Supplementary Data 2.xlsx`: `8c10fe4c248daa123a6ae9707b80c60e3ef54c18c810e432db93106e151ece10`

## Recorded runtime

The archived run used Python 3.15.0, NumPy 2.5.5, pandas 3.1.1 and SciPy
1.18.1. Install the focused environment from
`Analysis_Code/07_protein_projection` with:

```bash
python -m pip install -r requirements_gca_protein.txt
```

## Reproduce the analysis and source tables

From the extracted archive root, after downloading and extracting the source
supplementary archive:

```bash
python Analysis_Code/07_protein_projection/analyze_gca_protein.py \
  --protein-xlsx "/path/to/Supplementary Data 1-32/Supplementary Data 2.xlsx" \
  --manifest Manifests/FISUS40_frozen_genes.tsv \
  --outdir "/path/to/output"
```

The command regenerates:

- `GCA_FISUS40_partial_protein_results.json`
- `GCA_FISUS40_partial_protein_scores.tsv`
- `GCA_FISUS40_partial_protein_source_data.tsv`

The supplementary report DOCX is rebuilt from the result JSON with:

```bash
python Analysis_Code/07_protein_projection/build_supplementary_protein_report.py \
  --results "/path/to/output/GCA_FISUS40_partial_protein_results.json" \
  --outdocx "/path/to/output/Supplementary_Protein_Projection_V43.docx"
```

The primary score is the equal-weight mean of protein z-scores standardised
across the 128 tumours. Thirty-four measured FISUS40 proteins are included;
six unmeasured members are not imputed. Paired adjacent tissues use the same
tumour-derived means and standard deviations. The 40-member inclusion map is
`FISUS40_protein_mapping.tsv`.
