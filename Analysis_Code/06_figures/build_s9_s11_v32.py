from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


ROOT = Path(
    os.environ.get(
        "FISUS40_V18_ROOT",
        "outputs/revision_v17_novelty_20261125/v18_stats_bridge_20261126",
    )
)
ANA = ROOT / "analysis"
FIG = Path(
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
    "light": "#D9E2E8",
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
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def donor_primary() -> None:
    primary = pd.read_csv(ANA / "v18_spatial_donor_primary.tsv", sep="\t")
    threshold = pd.read_csv(ANA / "v18_threshold_sensitivity.tsv", sep="\t")
    continuous = pd.read_csv(ANA / "v18_continuous_gxc_model.tsv", sep="\t")
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.5))
    ax = axes[0, 0]
    labels = []
    y = np.arange(len(primary))
    for _, row in primary.iterrows():
        labels.append(
            f"{row['cohort']}  {row['comparison'].replace('G+C+_minus_', 'vs ')}"
        )
        color = COLORS["blue"] if row["cohort"] == "GSE270678" else COLORS["orange"]
        ax.errorbar(
            row["mean_donor_difference"],
            y[_],
            xerr=[
                [row["mean_donor_difference"] - row["bootstrap_ci_low"]],
                [row["bootstrap_ci_high"] - row["mean_donor_difference"]],
            ],
            fmt="o",
            color=color,
            ecolor=color,
            markersize=4,
            capsize=2,
            linewidth=1,
        )
    ax.axvline(0, color=COLORS["grey"], linestyle="--", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Donor mean FISUS40 difference (95% bootstrap CI)")
    ax.set_title("A  Donor-level primary inference")

    ax = axes[0, 1]
    for cohort, color in [
        ("GSE270678", COLORS["blue"]),
        ("GSE251950", COLORS["orange"]),
    ]:
        for comparison, linestyle in [
            ("G+C+_minus_G+C-", "-"),
            ("G+C+_minus_G-C+", "--"),
        ]:
            frame = threshold.loc[
                threshold["cohort"].eq(cohort)
                & threshold["comparison"].eq(comparison)
                & threshold["n_donors_tested"].ge(3)
            ].sort_values("threshold")
            ax.plot(
                frame["threshold"],
                frame["mean_donor_difference"],
                marker="o",
                color=color,
                linestyle=linestyle,
                linewidth=1.2,
                markersize=4,
                label=f"{cohort}, {comparison.rsplit('_', 1)[-1]}",
            )
    ax.axvline(0, color=COLORS["grey"], linestyle=":", linewidth=0.8)
    ax.axhline(0, color=COLORS["grey"], linewidth=0.7)
    ax.set_xlabel("Within-section G/C cut point (z)")
    ax.set_ylabel("Mean donor difference")
    ax.set_title("B  Cut-point sensitivity")
    ax.legend(frameon=False, ncol=2, loc="upper left")

    ax = axes[1, 0]
    interaction = continuous.loc[continuous["term"].eq("GxC")]
    x = np.arange(len(interaction))
    for i, (_, row) in enumerate(interaction.iterrows()):
        color = COLORS["blue"] if row["cohort"] == "GSE270678" else COLORS["orange"]
        ax.errorbar(
            i,
            row["estimate"],
            yerr=[
                [row["estimate"] - row["ci_low_cluster_t"]],
                [row["ci_high_cluster_t"] - row["estimate"]],
            ],
            fmt="o",
            color=color,
            capsize=3,
            markersize=5,
        )
        ax.text(
            i + 0.08,
            row["estimate"],
            f"Delta R2={row['delta_r2_interaction']:.4f}",
            va="center",
            fontsize=7,
        )
    ax.axhline(0, color=COLORS["grey"], linestyle="--", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(interaction["cohort"])
    ax.set_ylabel("Within-section G x C coefficient")
    ax.set_title("C  Continuous joint-state model")

    ax = axes[1, 1]
    icc = pd.read_csv(ANA / "v18_donor_icc_design_effect.tsv", sep="\t")
    binary = icc.loc[icc["value"].eq("state_G+C+")]
    ax.bar(
        binary["cohort"],
        binary["effective_n"],
        color=[COLORS["blue"], COLORS["orange"]],
        edgecolor="black",
        linewidth=0.4,
    )
    for i, row in enumerate(binary.itertuples()):
        ax.text(
            i,
            row.effective_n,
            f"ICC={row.icc_donor:.3f}; Deff={row.design_effect:.1f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax.set_ylim(0, max(binary["effective_n"]) * 1.18)
    ax.set_ylabel("Effective observations for G+C+ state")
    ax.set_title("D  State clustering and effective sample")
    fig.tight_layout()
    save(fig, "Figure13_donor_primary_threshold")


def paired_transition() -> None:
    samples = pd.read_csv(ANA / "v18_paired_transition_samples.tsv", sep="\t")
    effects = pd.read_csv(ANA / "v18_paired_transition_effects.tsv", sep="\t")
    meta = pd.read_csv(ANA / "v18_paired_transition_meta.tsv", sep="\t")
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.2))
    ax = axes[0, 0]
    transition_order = samples.groupby("transition").size().sort_values(
        ascending=False
    ).head(8).index.tolist()
    data = [
        samples.loc[samples["transition"].eq(label), "delta_FISUS40"].dropna()
        for label in transition_order
    ]
    ax.boxplot(
        data,
        tick_labels=transition_order,
        patch_artist=True,
        boxprops={"facecolor": COLORS["light"], "edgecolor": "black", "linewidth": 0.6},
        medianprops={"color": COLORS["red"], "linewidth": 1},
        whiskerprops={"linewidth": 0.6},
        capprops={"linewidth": 0.6},
    )
    ax.axhline(0, color=COLORS["grey"], linestyle="--", linewidth=0.8)
    ax.tick_params(axis="x", rotation=60)
    ax.set_ylabel("Delta FISUS40")
    ax.set_title("A  Paired transition distributions")

    ax = axes[0, 1]
    entered = effects.loc[
        effects["comparison"].eq("entered_G+C+_vs_not_joint")
    ]
    y = np.arange(len(entered))
    for i, (_, row) in enumerate(entered.iterrows()):
        ax.errorbar(
            row["estimate"],
            i,
            xerr=[
                [row["estimate"] - row["ci_low"]],
                [row["ci_high"] - row["estimate"]],
            ],
            fmt="o",
            color=COLORS["teal"],
            capsize=3,
            markersize=4,
        )
    ax.axvline(0, color=COLORS["grey"], linestyle="--", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(entered["cohort"])
    ax.invert_yaxis()
    ax.set_xlabel("Adjusted Delta FISUS40: entering G+C+ vs other")
    ax.set_title("B  Adjusted entry contrast")

    ax = axes[1, 0]
    both = effects.loc[effects["comparison"].eq("both_axes_up_vs_other")]
    y = np.arange(len(both))
    for i, (_, row) in enumerate(both.iterrows()):
        ax.errorbar(
            row["estimate"],
            i,
            xerr=[
                [row["estimate"] - row["ci_low"]],
                [row["ci_high"] - row["estimate"]],
            ],
            fmt="o",
            color=COLORS["orange"],
            capsize=3,
            markersize=4,
        )
    ax.axvline(0, color=COLORS["grey"], linestyle="--", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(both["cohort"])
    ax.invert_yaxis()
    ax.set_xlabel("Adjusted Delta FISUS40: both axes rise vs other")
    ax.set_title("C  Both-axes-up contrast")

    ax = axes[1, 1]
    ax.axis("off")
    rows = []
    for _, row in meta.iterrows():
        rows.append(
            [
                "Both axes up"
                if row["comparison"].startswith("both_axes")
                else "Entered G+C+",
                f"{row['estimate']:.3f}",
                f"{row['ci_low']:.3f} to {row['ci_high']:.3f}",
                f"{row['p']:.3f}",
                f"{row['I2']:.2f}",
            ]
        )
    table = ax.table(
        cellText=rows,
        colLabels=["Contrast", "Estimate", "95% CI", "p", "I2"],
        loc="center",
        cellLoc="center",
        colWidths=[0.32, 0.14, 0.32, 0.11, 0.10],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1.0, 1.7)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#D9D9D9")
        if row == 0:
            cell.set_facecolor("#264653")
            cell.get_text().set_color("white")
    ax.set_title("D  Random-effects synthesis")
    fig.tight_layout()
    save(fig, "Figure14_paired_transition")


def latent_module() -> None:
    selection = pd.read_csv(ANA / "v18_latent_component_selection.tsv", sep="\t")
    discovery = pd.read_csv(
        ANA / "v18_latent_discovery_correlations.tsv", sep="\t"
    )
    holdout = pd.read_csv(ANA / "v18_latent_holdout_validation.tsv", sep="\t")
    loadings = pd.read_csv(
        ANA / "v18_latent_component_loadings.tsv", sep="\t"
    )
    summary = pd.Series(
        json.loads((ANA / "v18_latent_module_summary.json").read_text())
    )
    selected = int(summary["selected_component"])

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.4))
    ax = axes[0, 0]
    ax.plot(
        selection["n_components"],
        selection["reconstruction_error"],
        marker="o",
        color=COLORS["blue"],
    )
    ax.axvline(
        int(summary["selected_k"]),
        color=COLORS["red"],
        linestyle="--",
        linewidth=2,
        label=f"locked k={int(summary['selected_k'])}",
    )
    ax.set_xlabel("NMF components")
    ax.set_ylabel("Reconstruction error")
    ax.set_title("A  Discovery-only component selection")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    colors = [
        COLORS["red"] if row["selected"] else COLORS["blue"]
        for _, row in discovery.iterrows()
    ]
    ax.bar(
        discovery["component"],
        discovery["rho_residual_K"],
        color=colors,
        edgecolor="black",
        linewidth=0.4,
    )
    ax.axhline(0, color=COLORS["grey"], linewidth=0.7)
    ax.set_xlabel("Component")
    ax.set_ylabel("Spearman rho with residual K")
    ax.set_title("B  Discovery association and component lock")

    ax = axes[1, 0]
    x = np.arange(len(holdout))
    width = 0.34
    ax.bar(
        x - width / 2,
        holdout["rho_residual_K"],
        width,
        color=COLORS["blue"],
        edgecolor="black",
        linewidth=0.4,
        label="Residual K",
    )
    ax.bar(
        x + width / 2,
        holdout["rho_FISUS40"],
        width,
        color=COLORS["orange"],
        edgecolor="black",
        linewidth=0.4,
        label="FISUS40",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(holdout["cohort"], rotation=20)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Spearman rho")
    ax.set_title("C  Frozen-module holdout validation")
    ax.legend(frameon=False, ncol=2)

    ax = axes[1, 1]
    top = loadings.head(15).iloc[::-1]
    ax.barh(
        top["gene"],
        top["loading"],
        color=np.where(top["within_FISUS40"], COLORS["orange"], COLORS["teal"]),
        edgecolor="black",
        linewidth=0.35,
    )
    ax.set_xlabel("Selected NMF gene loading")
    ax.set_title("D  Top genes in the selected module")
    ax.legend(
        handles=[
            Patch(facecolor=COLORS["orange"], edgecolor="black", label="FISUS40 gene"),
            Patch(facecolor=COLORS["teal"], edgecolor="black", label="Additional gene"),
        ],
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(1.0, 0.86),
    )
    fig.tight_layout()
    save(fig, "Figure15_latent_secretory_UPR_module")


def niche_archetype() -> None:
    annotation = pd.read_csv(ANA / "v18_niche_k4_annotation.tsv", sep="\t")
    enrichment = pd.read_csv(ANA / "v18_niche_k4_enrichment.tsv", sep="\t")
    donors = pd.read_csv(ANA / "v18_niche_k4_donor_counts.tsv", sep="\t")
    tests = pd.read_csv(ANA / "v18_niche_k4_donor_tests.tsv", sep="\t")
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.4))

    ax = axes[0, 0]
    feature_cols = [
        column for column in annotation.columns if column.startswith("centroid_z_")
    ]
    names = [column.removeprefix("centroid_z_") for column in feature_cols]
    image = annotation[feature_cols].to_numpy(float)
    im = ax.imshow(image, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=55, ha="right")
    ax.set_yticks(np.arange(len(annotation)))
    ax.set_yticklabels([f"Niche {int(value)}" for value in annotation["archetype"]])
    ax.set_title("A  Niche archetype centroids")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Mean neighbor score")

    ax = axes[0, 1]
    frame = enrichment.loc[enrichment["cohort"].eq("GSE270678")].sort_values(
        "archetype"
    )
    x = np.arange(len(frame))
    ax.bar(
        x - 0.18,
        frame["fraction_of_all_FISUS_high"],
        0.36,
        color=COLORS["red"],
        label="FISUS-high",
        edgecolor="black",
        linewidth=0.4,
    )
    ax.bar(
        x + 0.18,
        frame["fraction_of_all_FISUS_low"],
        0.36,
        color=COLORS["blue"],
        label="FISUS-low",
        edgecolor="black",
        linewidth=0.4,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"Niche {int(v)}" for v in frame["archetype"]])
    ax.set_ylabel("Fraction of G+C+ spots")
    ax.set_title("B  Spatial enrichment, training cohort", pad=20)
    ax.legend(
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
    )

    ax = axes[1, 0]
    top = tests["top_archetype"].iloc[0]
    subset = donors.loc[
        donors["cohort"].eq("GSE270678")
        & donors["archetype"].eq(top)
    ].copy()
    difference = (
        subset["fraction_high_in_archetype"]
        - subset["fraction_low_in_archetype"]
    ).dropna()
    ax.hist(difference, bins=10, color=COLORS["teal"], edgecolor="white")
    ax.axvline(0, color=COLORS["red"], linestyle="--", linewidth=1)
    ax.set_xlabel("FISUS-high minus FISUS-low fraction in top niche")
    ax.set_ylabel("Donors")
    ax.set_title("C  Donor-level reinforcement")

    ax = axes[1, 1]
    ax.axis("off")
    rows = [
        [
            "GSE251950" if row["cohort"] == "GSE251950" else "GSE270678",
            f"Niche {int(row['top_archetype'])}",
            f"{row['positive_donors']}/{row['n_donors']}",
            f"{row['mean_fraction_difference']:.3f}",
            "<0.0001"
            if row["wilcoxon_p"] < 0.0001
            else f"{row['wilcoxon_p']:.4f}",
        ]
        for _, row in tests.iterrows()
    ]
    table = ax.table(
        cellText=rows,
        colLabels=["Cohort", "Niche", "Donors", "Delta", "p"],
        loc="center",
        cellLoc="center",
        colWidths=[0.26, 0.16, 0.18, 0.18, 0.14],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1.1, 1.7)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#D9D9D9")
        if row == 0:
            cell.set_facecolor("#264653")
            cell.get_text().set_color("white")
    ax.set_title("D  Independent test cohort")
    fig.tight_layout()
    save(fig, "Figure16_niche_archetype_sensitivity")


def spatial_de() -> None:
    programs = pd.read_csv(ANA / "v18_gcplus_program_meta.tsv", sep="\t")
    genes = pd.read_csv(ANA / "v18_gcplus_gene_meta.tsv", sep="\t")
    programs = programs.loc[
        programs["gene_universe"].eq("exclude_FISUS40")
    ].sort_values("normal_p").head(15)
    genes = genes.loc[~genes["within_FISUS40"]].sort_values(
        "normal_p"
    ).head(15)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2))
    ax = axes[0]
    y = np.arange(len(programs))
    ax.barh(
        y,
        programs["meta_standardized_delta"],
        color=[
            COLORS["red"] if p < 0.05 else COLORS["blue"]
            for p in programs["FDR"]
        ],
        edgecolor="black",
        linewidth=0.4,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(programs["program"])
    ax.invert_yaxis()
    ax.set_xlabel("Meta standardized difference")
    ax.set_title("A  Programs excluding FISUS40 genes")

    ax = axes[1]
    y = np.arange(len(genes))
    colors = np.where(genes["meta_delta_log_cpm"] > 0, COLORS["orange"], COLORS["blue"])
    ax.barh(
        y,
        genes["meta_delta_log_cpm"],
        color=colors,
        edgecolor="black",
        linewidth=0.4,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(genes["gene"])
    ax.invert_yaxis()
    ax.set_xlabel("Meta delta logCPM")
    ax.axvline(0, color=COLORS["grey"], linewidth=0.7)
    ax.set_title("B  Top non-FISUS genes, exploratory")
    fig.tight_layout()
    save(fig, "Figure17_gcplus_independent_programs")


def main() -> None:
    donor_primary()
    paired_transition()
    latent_module()
    niche_archetype()
    spatial_de()
    print("figures written", FIG)


if __name__ == "__main__":
    main()
