from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.patches import FancyBboxPatch


ROOT = Path(
    os.environ.get(
        "FISUS40_V17_ROOT", "outputs/revision_v17_novelty_20261125"
    )
)
V17 = ROOT / "package_taxonomy_v4_20261126_final"
V18 = ROOT / "v18_stats_bridge_20261126"
ADV = Path(
    os.environ.get("FISUS40_ADV_ROOT", "outputs/advanced_drylab_20261125")
)
OUT = Path(
    os.environ.get(
        "FISUS40_FIGURE_OUT", Path(__file__).resolve().parent / "output"
    )
)

COLORS = {
    "blue": "#0077BB",
    "teal": "#009988",
    "orange": "#EE7733",
    "red": "#CC3311",
    "grey": "#777777",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def study_design() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")

    def box(x, y, w, h, title, detail, color):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            linewidth=0.8,
            edgecolor="#555555",
            facecolor=color,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2,
            y + h * 0.64,
            title,
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            detail,
            ha="center",
            va="center",
            fontsize=7.1,
            linespacing=1.2,
        )

    box(0.2, 5.35, 2.15, 1.15, "6 paired cohorts", "235 tumour-normal pairs\nG/C co-primary endpoints", "#DCEEE9")
    box(2.75, 5.35, 2.30, 1.15, "9 discovery cohorts", "45 Hallmark programmes\nresidual-K screen", "#DDEAF4")
    box(5.45, 5.35, 2.05, 1.15, "FOXM1 perturbation", "GSE197571\nGSE75243 context", "#FBE8E0")
    box(7.85, 5.35, 1.95, 1.15, "Bulk holdouts", "GSE84437\nTCGA-STAD\nGSE208099", "#E9EDF0")

    box(0.2, 3.40, 2.15, 1.15, "Frozen FISUS40", "20 secretion + 20 UPR\nSHA-256 locked", "#FFF1D8")
    box(2.75, 3.40, 2.30, 1.15, "Unsupervised module", "NMF, discovery only\nlocked component", "#FFF1D8")
    box(5.45, 3.40, 2.05, 1.15, "Single-cell context", "GSE167297\nepithelial and CNV checks", "#FBE8E0")
    box(7.85, 3.40, 1.95, 1.15, "Spatial cohorts", "GSE270678, 20 donors\nGSE251950, 10 donors", "#FBE8E0")

    box(1.25, 1.05, 2.25, 1.25, "Bulk result", "G-weighted rather than\nbulk G+C+-specific", "#E8F2F6")
    box(3.95, 1.05, 2.45, 1.25, "Spatial result", "G+C+ category enrichment\nin two cohorts", "#E8F2F6")
    box(6.85, 1.05, 2.45, 1.25, "Context result", "tumour-core/epithelial\nwith myeloid-CAF support", "#E8F2F6")

    arrows = [
        ((2.35, 5.92), (2.75, 5.92)),
        ((5.05, 5.92), (5.45, 5.92)),
        ((2.35, 5.35), (2.35, 4.55)),
        ((3.90, 5.35), (3.90, 4.55)),
        ((6.50, 5.35), (6.50, 4.55)),
        ((8.82, 5.35), (8.82, 4.55)),
        ((2.35, 3.40), (2.35, 2.30)),
        ((3.90, 3.40), (3.90, 2.30)),
        ((8.82, 3.40), (8.82, 2.30)),
        ((6.50, 3.40), (5.50, 2.30)),
    ]
    for start, end in arrows:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="-|>", color=COLORS["grey"], lw=0.8),
        )
    ax.text(
        5,
        6.85,
        "Discovery, matched-null testing and spatial validation",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
    )
    save(fig, "Figure1_study_design")


def pathway_discovery() -> None:
    data = pd.read_csv(
        ADV / "analysis" / "residual_K_pathway_cohort_results.tsv",
        sep="\t",
    )
    pooled = pd.read_csv(
        ADV / "analysis" / "residual_K_pathway_meta.tsv", sep="\t"
    )
    selected = data.loc[
        data["pathway"].isin(["Protein Secretion", "Unfolded Protein Response"])
    ].copy()
    order = [
        "GSE130823",
        "GSE15459",
        "GSE164166",
        "GSE5081",
        "GSE54129",
        "GSE55696",
        "GSE60662",
        "GSE66229",
        "GSE87666",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.1), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    top = pooled.sort_values(
        "estimate_rho", ascending=False
    ).head(15).iloc[::-1]
    ax.barh(
        top["pathway"],
        top["estimate_rho"],
        color=[
            COLORS["orange"]
            if name == "Protein Secretion"
            else COLORS["teal"]
            if name == "Unfolded Protein Response"
            else COLORS["blue"]
            for name in top["pathway"]
        ],
        edgecolor="black",
        linewidth=0.35,
    )
    ax.set_xlabel("Pooled residual-K rho")
    ax.set_title("A  Hallmark programme screen")

    ax = axes[1]
    for pathway, color, marker in [
        ("Protein Secretion", COLORS["orange"], "o"),
        ("Unfolded Protein Response", COLORS["teal"], "s"),
    ]:
        frame = selected.loc[selected["pathway"].eq(pathway)].set_index(
            "cohort"
        ).reindex(order)
        ax.plot(
            range(len(order)),
            frame["rho_axis_adjusted_residual_K"],
            marker=marker,
            color=color,
            linewidth=1.2,
            markersize=4,
            label=pathway,
        )
    ax.axhline(0, color=COLORS["grey"], linewidth=0.7)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=60, ha="right")
    ax.set_ylabel("Residual-K rho")
    ax.set_title("B  Nine discovery cohorts only")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "Figure4_residual_K_program_discovery")


def fisus_stability() -> None:
    table = pd.read_csv(
        V17 / "supplement" / "S3_leave_one_cohort_out_selection.tsv",
        sep="\t",
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.4), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    ax.bar(
        table["left_out_cohort"],
        table["overlap_with_FISUS40"],
        color=COLORS["teal"],
        edgecolor="black",
        linewidth=0.4,
    )
    ax.set_ylim(25, 40)
    ax.set_ylabel("FISUS40 genes recovered")
    ax.set_title("A  Leave-one-cohort selection")
    ax.tick_params(axis="x", rotation=55)

    ax = axes[1]
    genes = table["selected_genes"].str.split(";").explode().unique()
    matrix = []
    for _, row in table.iterrows():
        selected = set(row["selected_genes"].split(";"))
        matrix.append([gene in selected for gene in genes])
    ax.imshow(np.asarray(matrix, dtype=int), aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels(table["left_out_cohort"])
    ax.set_xticks([])
    ax.set_title("B  Gene recurrence across re-selections")
    ax.set_xlabel("Genes ordered by first recurrence")
    fig.tight_layout()
    save(fig, "Figure5_FISUS40_construction_stability")


def novelty_controls() -> None:
    head = pd.read_csv(
        V17 / "analysis" / "head_to_head_benchmarks.tsv", sep="\t"
    )
    null = pd.read_csv(
        V17 / "analysis" / "selection_aware_null_distribution.tsv", sep="\t"
    )["null_meta_rho"]
    cell = pd.read_csv(
        V17 / "analysis" / "cell_compartment_adjustment.tsv", sep="\t"
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0))
    ax = axes[0, 0]
    partial = head.pivot_table(
        index="comparison",
        columns="cohort",
        values="partial_rho_fisus_over_competitor",
    )
    im = ax.imshow(partial.to_numpy(float), aspect="auto", cmap="Blues", vmin=0, vmax=0.4)
    ax.set_xticks(range(len(partial.columns)))
    ax.set_xticklabels(partial.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(partial.index)))
    ax.set_yticklabels(partial.index)
    for row in range(partial.shape[0]):
        for col in range(partial.shape[1]):
            value = partial.iloc[row, col]
            if pd.notna(value):
                ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("A  Increment after prior programmes")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label="Partial rho")

    ax = axes[0, 1]
    ax.hist(null, bins=28, color=COLORS["grey"], edgecolor="white")
    ax.axvline(0.311, color=COLORS["red"], linewidth=1.5, label="Observed 0.311")
    ax.set_xlabel("Selection-aware null meta rho")
    ax.set_ylabel("Permutations")
    ax.set_title("B  Selection-aware null")
    ax.legend(frameon=False)

    ax = axes[1, 0]
    for cohort, color, marker in [
        ("GSE84437", COLORS["blue"], "o"),
        ("TCGA-STAD", COLORS["orange"], "s"),
    ]:
        frame = cell.loc[cell["cohort"].eq(cohort)]
        ax.plot(
            range(len(frame)),
            frame["partial_rho"],
            marker=marker,
            color=color,
            linewidth=1.1,
            label=cohort,
        )
    ax.set_xticks(range(len(frame)))
    ax.set_xticklabels(frame["adjustment"], rotation=35, ha="right")
    ax.set_ylabel("Partial rho")
    ax.set_title("C  Cell-state adjustment")
    ax.legend(frameon=False)

    ax = axes[1, 1]
    labels = [
        "Pooled Fisher-z",
        "Direct pooled-sample",
        "First-PC variance",
    ]
    values = [0.581, 0.597, 0.798]
    ax.bar(
        labels,
        values,
        color=[COLORS["blue"], COLORS["teal"], COLORS["orange"]],
        edgecolor="black",
        linewidth=0.4,
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Estimate")
    ax.set_title("D  Two correlation definitions")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    save(fig, "Figure9_novelty_controls")


def bulk_taxonomy() -> None:
    summary = pd.read_csv(
        ROOT / "analysis" / "four_state_bulk_fisus_summary.tsv", sep="\t"
    )
    counts = pd.read_csv(
        ROOT / "analysis" / "four_state_bulk_counts.tsv", sep="\t"
    )
    samples = pd.read_csv(
        ROOT / "analysis" / "four_state_bulk_sample_assignments.tsv", sep="\t"
    )
    binary = pd.read_csv(
        ROOT / "analysis" / "four_state_bulk_binary_models.tsv", sep="\t"
    )
    samples = samples.loc[samples["cohort"].eq("TCGA-STAD")].copy()
    covariates = [
        "FOXM1_signature",
        "Epi",
        "immune",
        "CAF",
        "plasma",
        "chief",
        "FISUS40",
    ]
    for column in covariates:
        samples[column] = (
            samples[column] - samples[column].mean()
        ) / samples[column].std(ddof=0)
    codes = {"G-C-": 0, "G+C-": 1, "G-C+": 2, "G+C+": 3}
    outcome = samples["four_state"].map(codes).astype(int)
    model = sm.MNLogit(
        outcome,
        sm.add_constant(samples[covariates]),
    ).fit(disp=False, maxiter=500)
    rows = []
    for alternative, state in [(1, "G+C-"), (2, "G-C+"), (3, "G+C+")]:
        index = alternative - 1
        beta = float(model.params.loc["FISUS40"].iloc[index])
        se = float(model.bse.loc["FISUS40"].iloc[index])
        rows.append(
            {
                "cohort": "TCGA-STAD",
                "state_vs_G-C-": state,
                "OR_per_SD": np.exp(beta),
                "ci_low": np.exp(beta - 1.96 * se),
                "ci_high": np.exp(beta + 1.96 * se),
                "p": float(model.pvalues.loc["FISUS40"].iloc[index]),
            }
        )
    multi = pd.DataFrame(rows)
    multi.to_csv(
        V18 / "analysis" / "v18_bulk_multinomial_corrected.tsv",
        sep="\t",
        index=False,
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.2))
    ax = axes[0, 0]
    states = ["G+C+", "G+C-", "G-C+", "G-C-"]
    bottom = np.zeros(counts["cohort"].nunique())
    cohorts = counts["cohort"].unique().tolist()
    for state, color in zip(states, [COLORS["orange"], "#7A9CB8", COLORS["teal"], "#BDBDBD"]):
        values = counts.loc[counts["state"].eq(state)].set_index("cohort").reindex(cohorts)["fraction"].to_numpy()
        ax.bar(cohorts, values, bottom=bottom, color=color, edgecolor="white", linewidth=0.4, label=state)
        bottom += values
    ax.set_ylim(0, 1)
    ax.set_ylabel("Sample fraction")
    ax.set_title("A  State prevalence")
    ax.legend(frameon=False, fontsize=6.5, ncol=2)
    ax.tick_params(axis="x", rotation=35)

    ax = axes[0, 1]
    med = summary.pivot_table(index="state", columns="cohort", values="median")
    med = med.reindex(["G+C+", "G+C-", "G-C+", "G-C-"])
    im = ax.imshow(med.to_numpy(float), aspect="auto", cmap="RdBu_r", vmin=-0.8, vmax=0.8)
    ax.set_xticks(range(len(med.columns)))
    ax.set_xticklabels(med.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(med.index)))
    ax.set_yticklabels(med.index)
    for row in range(med.shape[0]):
        for col in range(med.shape[1]):
            ax.text(col, row, f"{med.iloc[row, col]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("B  Median FISUS40 by state")

    ax = axes[1, 0]
    model_order = [
        ("cell_state_base", "Cell-state base", COLORS["grey"]),
        ("plus_G_C_K_GxC", "+ G/C/K", COLORS["blue"]),
        ("plus_G_C_K_GxC_FISUS40", "+ FISUS40", COLORS["teal"]),
    ]
    cohorts = ["GSE84437", "TCGA-STAD"]
    positions = np.arange(len(cohorts))
    width = 0.24
    for model_index, (model_name, label, color) in enumerate(model_order):
        rows = (
            binary.loc[binary["model"].eq(model_name)]
            .set_index("cohort")
            .reindex(cohorts)
        )
        values = rows["cv_auc_mean"].to_numpy(float)
        yerr = np.vstack(
            [
                values - rows["cv_auc_ci_low"].to_numpy(float),
                rows["cv_auc_ci_high"].to_numpy(float) - values,
            ]
        )
        ax.bar(
            positions + (model_index - 1) * width,
            values,
            width,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            yerr=yerr,
            capsize=2.5,
            label=label,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(cohorts)
    ax.set_ylim(0.6, 1.01)
    ax.set_ylabel("Repeated CV AUC (95% empirical interval)")
    ax.set_title("C  Incremental discrimination after G/C/K")
    ax.legend(frameon=False, ncol=3, loc="lower center")
    ax.text(
        0.0,
        -0.20,
        "25 repeats of stratified 5-fold CV\n"
        "FISUS40 increment after G/C/K: +0.00040 and +0.00002",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.5,
        color="#444444",
    )

    ax = axes[1, 1]
    y = np.arange(len(multi))
    ax.errorbar(
        multi["OR_per_SD"],
        y,
        xerr=[
            multi["OR_per_SD"] - multi["ci_low"],
            multi["ci_high"] - multi["OR_per_SD"],
        ],
        fmt="o",
        color=COLORS["blue"],
        capsize=3,
        linewidth=1,
    )
    ax.set_xscale("log")
    ax.axvline(1, color=COLORS["grey"], linestyle="--", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(multi["state_vs_G-C-"])
    ax.set_xlabel("OR per SD")
    ax.set_title("D  TCGA multinomial state")
    fig.tight_layout()
    save(fig, "Figure11_bulk_taxonomy_enrichment")


def spatial_taxonomy() -> None:
    primary = pd.read_csv(V18 / "analysis" / "v18_spatial_donor_primary.tsv", sep="\t")
    niche = pd.read_csv(
        ROOT / "analysis" / "four_state_spatial_niche_composition.tsv",
        sep="\t",
    )
    rng = np.random.default_rng(20261126)
    summary_rows = []
    for (cohort, feature), frame in niche.groupby(
        ["cohort", "neighborhood_feature"]
    ):
        donor = frame.groupby("donor")["difference"].mean().dropna().to_numpy(float)
        if len(donor) < 3:
            continue
        draws = rng.choice(donor, size=(10000, len(donor)), replace=True).mean(axis=1)
        summary_rows.append(
            {
                "cohort": cohort,
                "feature": feature.replace("neighbor_", ""),
                "estimate": donor.mean(),
                "ci_low": np.quantile(draws, 0.025),
                "ci_high": np.quantile(draws, 0.975),
                "positive_donors": int((donor > 0).sum()),
                "n_donors": len(donor),
            }
        )
    niche_summary = pd.DataFrame(summary_rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.4))
    ax = axes[0]
    y = np.arange(len(primary))
    for i, row in primary.iterrows():
        color = COLORS["blue"] if row["cohort"] == "GSE270678" else COLORS["orange"]
        ax.errorbar(
            row["mean_donor_difference"],
            i,
            xerr=[
                [row["mean_donor_difference"] - row["bootstrap_ci_low"]],
                [row["bootstrap_ci_high"] - row["mean_donor_difference"]],
            ],
            fmt="o",
            color=color,
            capsize=3,
            markersize=4,
        )
    ax.axvline(0, color=COLORS["grey"], linestyle="--", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [
            f"{row['cohort']}  {row['comparison'].replace('G+C+_minus_', 'vs ')}"
            for _, row in primary.iterrows()
        ]
    )
    ax.invert_yaxis()
    ax.set_xlabel("Donor mean FISUS40 difference")
    ax.set_title("A  Donor-level G+C+ enrichment")

    ax = axes[1]
    frame = niche_summary.loc[niche_summary["cohort"].eq("GSE270678")].copy()
    order = [
        "tumor_core",
        "Epi",
        "macrophage",
        "CAF",
        "myeloid",
        "chief",
        "plasma",
        "TLS",
    ]
    frame = frame.set_index("feature").reindex(order).dropna().reset_index()
    y = np.arange(len(frame))
    for i, row in frame.iterrows():
        ax.errorbar(
            row["estimate"],
            i,
            xerr=[
                [row["estimate"] - row["ci_low"]],
                [row["ci_high"] - row["estimate"]],
            ],
            fmt="o",
            color=COLORS["teal"] if row["estimate"] > 0 else COLORS["red"],
            capsize=3,
            markersize=4,
        )
    ax.axvline(0, color=COLORS["grey"], linestyle="--", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(frame["feature"])
    ax.invert_yaxis()
    ax.set_xlabel("Donor mean neighbourhood difference")
    ax.set_title("B  FISUS-high minus low, GSE270678")
    fig.tight_layout()
    save(fig, "Figure12_spatial_taxonomy_niche")
    niche_summary.to_csv(
        OUT.parent / "v18_niche_donor_bootstrap.tsv",
        sep="\t",
        index=False,
    )


def main() -> None:
    study_design()
    pathway_discovery()
    fisus_stability()
    novelty_controls()
    bulk_taxonomy()
    spatial_taxonomy()
    print("revised figures written", OUT)


if __name__ == "__main__":
    main()
