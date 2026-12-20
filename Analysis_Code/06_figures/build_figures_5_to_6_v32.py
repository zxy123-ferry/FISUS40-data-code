from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


WORK = Path(__file__).resolve().parent
CODE_ROOT = WORK.parents[1]
OUTPUTS = Path(os.environ.get("FISUS40_OUTPUTS_ROOT", "outputs"))
NOVELTY = Path(
    os.environ.get(
        "FISUS40_NOVELTY_DATA", CODE_ROOT / "Source_Data" / "Novelty"
    )
)
ADV = Path(os.environ.get("FISUS40_ADV_ROOT", NOVELTY))
V17 = Path(os.environ.get("FISUS40_V17_ROOT", NOVELTY))
V20 = Path(os.environ.get("FISUS40_V20_ROOT", NOVELTY))
V19 = Path(os.environ.get("FISUS40_V19_ROOT", NOVELTY))
TAXONOMY = Path(os.environ.get("FISUS40_TAXONOMY_ROOT", NOVELTY))
COARSENING = Path(
    os.environ.get(
        "FISUS40_COARSENING_DATA", CODE_ROOT / "Source_Data" / "Coarsening"
    )
)
FIGURES = Path(
    os.environ.get("FISUS40_FIGURE_DIR", CODE_ROOT.parents[1] / "Figures")
)

COLORS = {
    "blue": "#2F6F9F",
    "teal": "#2A9D8F",
    "orange": "#D97745",
    "gold": "#D8B25A",
    "navy": "#264653",
    "grey": "#6F7782",
    "light_grey": "#D8DDE3",
    "pale_blue": "#E8F1F7",
    "pale_teal": "#E6F3F0",
    "pale_orange": "#F8ECE5",
    "pale_gold": "#F7F0DD",
    "Ouyang7": "#1B6CA8",
    "NOX5-14": "#C8553D",
    "GSE270678": "#2A9D8F",
    "GSE251950": "#E76F51",
}


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.9,
            "ytick.labelsize": 8.9,
            "legend.fontsize": 8.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIGURES / f"{stem}.png",
        dpi=450,
        bbox_inches="tight",
        pad_inches=0.08,
    )
    fig.savefig(
        FIGURES / f"{stem}.pdf",
        bbox_inches="tight",
        pad_inches=0.08,
    )
    plt.close(fig)


def title(axis, panel: str, text: str, pad: float = 7.0) -> None:
    axis.set_title(
        f"{panel}  {text}",
        loc="left",
        pad=pad,
        fontsize=10.8,
        fontweight="bold",
    )


def clean_axis(axis) -> None:
    axis.grid(axis="y", color="#E7EBEF", linewidth=0.6, zorder=0)
    axis.set_axisbelow(True)
    axis.tick_params(length=3, width=0.7, pad=2.5)



def build_figure2() -> None:
    meta = pd.read_csv(
        OUTPUTS
        / "regulator_analysis_20261123"
        / "coprimary_analysis"
        / "paired_G_C_K_meta.tsv",
        sep="\t",
    )
    risk = pd.read_csv(
        ADV / "double_high_absolute_risk_differences.tsv", sep="\t"
    )
    risk_meta = pd.read_csv(
        ADV / "double_high_risk_difference_meta.tsv", sep="\t"
    ).iloc[0]
    bivariate = pd.read_csv(
        V17 / "G_C_bivariate_structure.tsv", sep="\t"
    ).iloc[0]
    codirection = pd.read_csv(
        V17 / "G_C_codirection_summary.tsv", sep="\t"
    )
    pooled = codirection.loc[
        codirection["comparison"].eq("pooled_Fisher_z")
    ].iloc[0]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.5, 8.5),
        constrained_layout=True,
    )

    ax = axes[0, 0]
    labels = {"G_z": "ΔG", "C_z": "ΔC", "K": "ΔK"}
    colors = [COLORS["orange"], COLORS["teal"], COLORS["blue"]]
    y = np.arange(len(meta))
    for yi, (_, row), color in zip(y, meta.iterrows(), colors):
        ax.errorbar(
            row["estimate"],
            yi,
            xerr=np.array(
                [
                    [row["estimate"] - row["ci_low"]],
                    [row["ci_high"] - row["estimate"]],
                ]
            ),
            fmt="o",
            color=color,
            capsize=4,
            markersize=7,
            linewidth=1.3,
        )
        ax.text(
            row["ci_high"] + 0.035,
            yi,
            f"{row['estimate']:.3f}",
            va="center",
            fontsize=8.6,
            color=color,
        )
    ax.axvline(0, color=COLORS["grey"], linestyle="--", linewidth=0.8)
    ax.set_yticks(y, [labels[item] for item in meta["trait"]])
    ax.invert_yaxis()
    ax.set_xlim(-0.10, 1.47)
    ax.set_xlabel("Epithelial-adjusted paired change")
    title(ax, "A", "G and C co-primary endpoints")
    clean_axis(ax)

    ax = axes[0, 1]
    x = np.arange(len(risk))
    ax.bar(
        x,
        risk["risk_difference"],
        color=COLORS["teal"],
        width=0.72,
        edgecolor="white",
        linewidth=0.6,
    )
    ax.axhline(
        risk_meta["estimate"],
        color=COLORS["orange"],
        linewidth=1.4,
        linestyle="--",
    )
    ax.text(
        0.02,
        0.96,
        f"Random-effects ARD={risk_meta['estimate']:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.2,
        color=COLORS["orange"],
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )
    ax.set_xticks(
        x,
        [item.replace("GSE", "GSE\n") for item in risk["cohort"]],
        rotation=0,
    )
    ax.set_ylabel("Tumour-normal absolute\nrisk difference")
    ax.set_ylim(0, 0.86)
    title(ax, "B", "Double-high fraction across cohorts")
    clean_axis(ax)

    ax = axes[1, 0]
    total_pairs = risk["n_pairs"].sum()
    overall = [
        (risk["normal_fraction"] * risk["n_pairs"]).sum() / total_pairs,
        (risk["tumor_fraction"] * risk["n_pairs"]).sum() / total_pairs,
    ]
    bars = ax.bar(
        ["Adjacent", "Tumour"],
        overall,
        color=[COLORS["light_grey"], COLORS["teal"]],
        width=0.58,
        edgecolor="white",
        linewidth=0.7,
    )
    for bar, value in zip(bars, overall):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.032,
            f"{value * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
        )
    ax.set_ylim(0, 0.78)
    ax.set_ylabel("Mean double-high fraction")
    title(ax, "C", "Joint G/C-high state")
    ax.text(
        0.97,
        0.93,
        f"I²={risk_meta['I2'] * 100:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color="#46505A",
    )
    clean_axis(ax)

    ax = axes[1, 1]
    values = [
        float(pooled["rho_delta_G_delta_C"]),
        float(bivariate["correlation"]),
        float(bivariate["PC1_variance_fraction"]),
    ]
    labels = [
        "Pooled\nFisher-z",
        "Direct\ncorrelation",
        "First-PC\nvariance",
    ]
    bars = ax.bar(
        labels,
        values,
        color=[COLORS["blue"], COLORS["teal"], COLORS["gold"]],
        width=0.62,
        edgecolor="white",
        linewidth=0.7,
    )
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.025,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
        )
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Estimate")
    title(ax, "D", "Joint G/C structure")
    ax.text(
        0.02,
        0.96,
        "80.0% of pairs increased on both axes",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.2,
        color="#46505A",
    )
    clean_axis(ax)

    fig.suptitle(
        "G/C co-primary endpoints and co-elevation",
        fontsize=12.4,
        fontweight="bold",
    )
    save(fig, "Figure2_v24_coprimary")


def build_figure3() -> None:
    pathway = pd.read_csv(ADV / "residual_K_pathway_meta.tsv", sep="\t")
    sensitivity = pd.read_csv(
        ADV / "secretory_UPR_full_composition_sensitivity_cohorts.tsv",
        sep="\t",
    )
    leave = pd.read_csv(
        ADV / "FISUS40_leave_one_cohort_out_selection.tsv", sep="\t"
    )
    frequency = pd.read_csv(
        ADV / "FISUS40_leave_one_cohort_out_gene_frequency.tsv", sep="\t"
    )
    validation = pd.read_csv(
        ADV / "FISUS_frozen_bulk_validation.tsv", sep="\t"
    )
    null = pd.read_csv(V17 / "expression_matched_nulls.tsv", sep="\t")
    paired = pd.read_csv(
        ADV / "GSE208099_FISUS40_paired_deltas.tsv", sep="\t"
    )

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(8.5, 10.0),
        constrained_layout=True,
    )

    ax = axes[0, 0]
    top = pathway.sort_values("estimate_rho", ascending=False).head(15).iloc[::-1]
    color_map = {
        "Protein Secretion": COLORS["orange"],
        "Unfolded Protein Response": COLORS["teal"],
    }
    ax.barh(
        top["pathway"],
        top["estimate_rho"],
        color=[color_map.get(item, COLORS["blue"]) for item in top["pathway"]],
        height=0.74,
    )
    ax.axvline(0, color="#333333", linewidth=0.6)
    ax.set_xlabel("Pooled residual-K rho")
    ax.tick_params(axis="y", labelsize=8.8)
    title(ax, "A", "Hallmark screen")
    clean_axis(ax)

    ax = axes[0, 1]
    discovery = sensitivity.loc[
        ~sensitivity["cohort"].str.contains("holdout", case=False, na=False)
    ].copy()
    if len(discovery) != 9:
        raise ValueError(
            f"Expected nine discovery cohorts, found {len(discovery)} "
            f"in {discovery['cohort'].tolist()}."
        )
    matrix = discovery[["PS_rho", "UPR_rho"]].to_numpy(float)
    image = ax.imshow(
        matrix,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-0.2,
        vmax=0.5,
    )
    ax.set_xticks([0, 1], ["Secretion", "UPR"])
    ax.set_yticks(np.arange(len(discovery)), discovery["cohort"], fontsize=9.2)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                f"{matrix[row, column]:.2f}",
                ha="center",
                va="center",
                fontsize=8.4,
                color="black",
            )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.04)
    colorbar.ax.tick_params(labelsize=8.5)
    colorbar.set_label("Partial rho", fontsize=8.3)
    title(ax, "B", "Nine discovery cohorts only")

    ax = axes[1, 0]
    leave_order = leave["left_out_cohort"].tolist()
    ax.bar(
        leave_order,
        leave["overlap_with_FISUS40"],
        color=COLORS["teal"],
        width=0.72,
    )
    ax.set_ylim(25, 40)
    ax.set_ylabel("Genes recovered / 40")
    ax.tick_params(axis="x", rotation=55, labelsize=8.6)
    title(ax, "C", "Leave-one-out recovery")
    clean_axis(ax)

    ax = axes[1, 1]
    top_frequency = frequency.sort_values(
        "leave_one_out_selection_frequency", ascending=False
    ).head(16).iloc[::-1]
    ax.barh(
        top_frequency["gene"],
        top_frequency["leave_one_out_selection_frequency"],
        color=COLORS["gold"],
        height=0.72,
    )
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Selection frequency")
    ax.tick_params(axis="y", labelsize=8.6)
    title(ax, "D", "Recurrent genes")
    clean_axis(ax)

    ax = axes[2, 0]
    order = ["GSE84437", "TCGA-STAD", "GSE208099"]
    frames = validation.loc[validation["signature_size"].eq(40)].set_index(
        "cohort"
    )
    values = frames.loc[order, "rho_full_composition_residual_K"].to_numpy(
        float
    )
    y = np.arange(3)
    ax.hlines(y, 0, values, color=COLORS["light_grey"], linewidth=4.0)
    ax.scatter(values, y, color=COLORS["teal"], s=58, zorder=3)
    for yi, value in zip(y, values):
        ax.text(
            value + 0.018,
            yi,
            f"{value:.3f}",
            va="center",
            fontsize=8.6,
        )
    ax.axvline(0, color="#777777", linestyle="--", linewidth=0.7)
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.45)
    ax.set_xlabel("Residual-K rho")
    title(ax, "E", "Bulk validation")
    clean_axis(ax)

    ax = axes[2, 1]
    x = np.arange(len(null))
    width = 0.34
    ax.bar(
        x - width / 2,
        null["matched_true_rho"],
        width,
        color=COLORS["orange"],
        label="FISUS40",
    )
    ax.bar(
        x + width / 2,
        null["matched_null_mean"],
        width,
        yerr=null["matched_null_sd"],
        color=COLORS["light_grey"],
        capsize=2.5,
        label="Matched genes",
    )
    ax.set_xticks(
        x,
        [
            item.replace("GSE", "GSE\n").replace("TCGA-STAD", "TCGA")
            for item in null["cohort"]
        ],
        rotation=0,
    )
    ax.set_ylabel("Residual-K rho")
    ax.set_ylim(0, 0.43)
    ax.set_ylim(0, 0.52)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    title(ax, "F", "Expression-matched nulls")
    clean_axis(ax)

    ax = axes[3, 0]
    ax.scatter(
        paired["delta_FISUS40"],
        paired["delta_K"],
        color=COLORS["orange"],
        s=34,
        alpha=0.88,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.axhline(0, color="#777777", linestyle="--", linewidth=0.65)
    ax.axvline(0, color="#777777", linestyle="--", linewidth=0.65)
    ax.set_xlabel("Tumour-normal ΔFISUS40")
    ax.set_ylabel("Tumour-normal ΔK")
    rho = paired[["delta_FISUS40", "delta_K"]].corr(method="spearman").iloc[
        0, 1
    ]
    ax.text(
        0.04,
        0.96,
        f"Spearman rho={rho:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
    )
    title(ax, "G", "GSE208099 paired validation")

    ax = axes[3, 1]
    sizes = validation.pivot(
        index="cohort",
        columns="signature_size",
        values="rho_full_composition_residual_K",
    ).loc[order]
    width = 0.24
    for offset, size, color in [
        (-width, 30, COLORS["light_grey"]),
        (0, 40, COLORS["teal"]),
        (width, 50, COLORS["navy"]),
    ]:
        ax.bar(
            np.arange(3) + offset,
            sizes[size],
            width=width,
            color=color,
            label=f"FISUS{size}",
        )
    ax.set_xticks(
        np.arange(3),
        ["GSE84437", "TCGA", "GSE208099"],
        rotation=0,
    )
    ax.set_ylabel("Residual-K rho")
    ax.set_ylim(0, 0.42)
    ax.set_ylim(0, 0.47)
    ax.legend(frameon=False, loc="upper left", ncol=3)
    title(ax, "H", "Signature-size sensitivity")
    clean_axis(ax)

    fig.suptitle(
        "Discovery, construction and external validation of FISUS40",
        fontsize=12.8,
        fontweight="bold",
    )
    save(fig, "Figure3_v24_construction_validation")


def fisher_ci(
    rho: np.ndarray | float,
    n: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    rho_array = np.asarray(rho, dtype=float)
    n_array = np.asarray(n, dtype=float)
    z = np.arctanh(np.clip(rho_array, -0.999, 0.999))
    se = 1 / np.sqrt(np.maximum(n_array - 3, 1))
    return np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)


def build_figure4() -> None:
    target = pd.read_csv(
        V20 / "v20_target_aligned_comparisons.tsv", sep="\t"
    )
    target_meta = pd.read_csv(
        V20 / "v20_target_aligned_hksj_meta.tsv", sep="\t"
    )
    published_meta = pd.read_csv(
        V20 / "v20_published_weight_hksj_meta.tsv", sep="\t"
    )
    published = pd.read_csv(
        V19 / "published_upr_head_to_head_per_cohort.tsv", sep="\t"
    )
    models = {
        "Ouyang7_2024": ("Ouyang7", COLORS["Ouyang7"]),
        "NOX514_2026": ("NOX5-14", COLORS["NOX5-14"]),
    }
    cohorts = ["GSE84437", "GSE208099", "TCGA-STAD"]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.6, 8.5),
        constrained_layout=True,
    )

    ax = axes[0, 0]
    y = 0
    tick_positions = []
    tick_labels = []
    for model, (label, color) in models.items():
        for cohort in cohorts:
            row = target.loc[
                target["model"].eq(model) & target["cohort"].eq(cohort)
            ].iloc[0]
            low, high = fisher_ci(row["fisus_partial_rho_after_target"], row["n"])
            ax.errorbar(
                row["fisus_partial_rho_after_target"],
                y,
                xerr=np.array(
                    [
                        [row["fisus_partial_rho_after_target"] - low],
                        [high - row["fisus_partial_rho_after_target"]],
                    ]
                ),
                fmt="o",
                color=color,
                capsize=3,
                markersize=5.5,
            )
            ax.text(
                high + 0.012,
                y,
                f"n={int(row['n'])}",
                va="center",
                fontsize=8.0,
                color="#444444",
            )
            tick_positions.append(y)
            tick_labels.append(f"{label} | {cohort.replace('TCGA-STAD', 'TCGA')}")
            y += 1
    ax.axvline(0, color="#777777", linestyle="--", linewidth=0.7)
    ax.set_yticks(tick_positions, tick_labels)
    ax.invert_yaxis()
    ax.set_xlim(-0.06, 0.52)
    ax.set_xlabel("Partial rho after target-aligned comparator")
    title(ax, "A", "Per-cohort associations")
    clean_axis(ax)

    ax = axes[0, 1]
    x = np.arange(len(cohorts))
    width = 0.34
    for offset, model in zip([-width / 2, width / 2], models):
        label, color = models[model]
        frame = target.loc[target["model"].eq(model)].set_index("cohort").reindex(
            cohorts
        )
        ax.bar(
            x + offset,
            frame["incremental_r2_fisus"],
            width,
            color=color,
            label=label,
        )
    ax.set_xticks(
        x,
        [item.replace("TCGA-STAD", "TCGA") for item in cohorts],
    )
    ax.set_ylabel("Incremental R²")
    ax.set_ylim(0, 0.135)
    ax.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
    )
    title(ax, "B", "Incremental variance", pad=27)
    clean_axis(ax)

    ax = axes[1, 0]
    heterogeneity = pd.concat(
        [
            target_meta.assign(source="Target-aligned"),
            published_meta.assign(source="Published weights"),
        ],
        ignore_index=True,
    )
    labels = [
        f"{models[row.model][0]} | {row.source}"
        for row in heterogeneity.itertuples()
    ]
    y = np.arange(len(heterogeneity))
    for yi, row in enumerate(heterogeneity.itertuples()):
        label, color = models[row.model]
        ax.errorbar(
            row.rho,
            yi,
            xerr=np.array([[row.rho - row.ci_low], [row.ci_high - row.rho]]),
            fmt="D" if row.source == "Target-aligned" else "s",
            markerfacecolor="white" if row.source == "Target-aligned" else color,
            markeredgecolor=color,
            color=color,
            capsize=3,
            markersize=5.5,
        )
        ax.text(
            0.63,
            yi,
            f"I²={row.I2:.2f}",
            va="center",
            fontsize=8.0,
            color=color,
        )
    ax.axvline(0, color="#777777", linestyle="--", linewidth=0.7)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(-0.33, 0.73)
    ax.set_xlabel("Descriptive HKSJ synthesis (95% CI)")
    title(ax, "C", "Heterogeneous magnitude")
    clean_axis(ax)

    ax = axes[1, 1]
    for offset, model in zip([-width / 2, width / 2], models):
        label, color = models[model]
        frame = (
            published.loc[published["comparison"].eq(model)]
            .set_index("cohort")
            .reindex(cohorts)
        )
        ax.bar(
            x + offset,
            frame["partial_rho_fisus_over_competitor"],
            width,
            color=color,
            label=label,
        )
    ax.set_xticks(
        x,
        [item.replace("TCGA-STAD", "TCGA") for item in cohorts],
    )
    ax.set_ylabel("Partial rho")
    ax.set_ylim(0, 0.38)
    ax.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
    )
    title(ax, "D", "Published-weight sensitivity", pad=27)
    clean_axis(ax)

    fig.suptitle(
        "Per-cohort incremental associations after comparator adjustment",
        fontsize=12.2,
        fontweight="bold",
    )
    save(fig, "Figure4_v24_comparator_programmes")


def build_figure5() -> None:
    donor = pd.read_csv(
        V17 / "four_state_spatial_donor_differences.tsv", sep="\t"
    )
    summary = pd.read_csv(V20 / "v18_spatial_donor_primary.tsv", sep="\t")
    summary = summary.loc[summary["threshold"].eq(0.0)].copy()
    threshold = pd.read_csv(V20 / "v18_threshold_sensitivity.tsv", sep="\t")
    reference = pd.read_csv(
        V20 / "v18_independent_reference_summary.tsv", sep="\t"
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.7, 8.6),
        constrained_layout=True,
    )

    ax = axes[0, 0]
    comparisons = [
        "G+C+_minus_G+C-",
        "G+C+_minus_G-C+",
        "G+C+_minus_G-C-",
    ]
    labels = ["vs G+C-", "vs G-C+", "vs G-C-"]
    y = np.arange(len(comparisons))
    handles = [
        Line2D([0], [0], color=COLORS["GSE270678"], marker="o", label="GSE270678"),
        Line2D([0], [0], color=COLORS["GSE251950"], marker="D", label="GSE251950"),
    ]
    for cohort, offset, marker in [
        ("GSE270678", -0.13, "o"),
        ("GSE251950", 0.13, "D"),
    ]:
        frame = (
            summary.loc[summary["cohort"].eq(cohort)]
            .set_index("comparison")
            .reindex(comparisons)
        )
        ax.errorbar(
            frame["mean_donor_difference"],
            y + offset,
            xerr=np.vstack(
                [
                    frame["mean_donor_difference"]
                    - frame["bootstrap_ci_low"],
                    frame["bootstrap_ci_high"]
                    - frame["mean_donor_difference"],
                ]
            ),
            fmt=marker,
            color=COLORS[cohort],
            capsize=3,
            label=cohort,
        )
        for yi, (_, row) in zip(y + offset, frame.iterrows()):
            ax.text(
                row["bootstrap_ci_high"] + 0.012,
                yi,
                f"{int(row['n_positive'])}/{int(row['n_donors_tested'])}",
                va="center",
                fontsize=8.0,
                color=COLORS[cohort],
            )
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.1, 0.72)
    ax.set_xlabel("Donor-mean FISUS40 difference (95% CI)")
    title(ax, "A", "G+C+ spatial contrast")
    clean_axis(ax)

    ax = axes[0, 1]
    subset = donor.loc[
        donor["comparison"].isin(["G+C+_minus_G+C-", "G+C+_minus_G-C+"])
    ]
    positions = []
    tick_labels = []
    position = 0.0
    for cohort in ["GSE270678", "GSE251950"]:
        for comparison in ["G+C+_minus_G+C-", "G+C+_minus_G-C+"]:
            values = subset.loc[
                subset["cohort"].eq(cohort)
                & subset["comparison"].eq(comparison),
                "difference",
            ].to_numpy(float)
            jitter = np.linspace(-0.12, 0.12, len(values))
            ax.scatter(
                np.full(len(values), position) + jitter,
                values,
                s=20,
                color=COLORS[cohort],
                alpha=0.82,
                linewidth=0,
            )
            ax.hlines(
                np.median(values),
                position - 0.20,
                position + 0.20,
                color="black",
                linewidth=1.1,
            )
            positions.append(position)
            tick_labels.append(
                f"{cohort.replace('GSE', '')}\n"
                f"vs {comparison.split('_minus_')[1]}"
            )
            position += 1.0
        position += 0.55
    ax.axhline(0, color="#777777", linestyle="--", linewidth=0.7)
    ax.set_xticks(positions, tick_labels, fontsize=8.5)
    ax.set_ylabel("Donor difference")
    title(ax, "B", "Every-donor direction")
    clean_axis(ax)

    ax = axes[1, 0]
    for cohort, marker, text_offset in [
        ("GSE270678", "o", 0.035),
        ("GSE251950", "D", 0.085),
    ]:
        frame = threshold.loc[
            threshold["cohort"].eq(cohort)
            & threshold["comparison"].eq("G+C+_minus_G+C-")
        ].sort_values("threshold")
        fraction = frame["n_positive"] / frame["n_donors_tested"]
        ax.plot(
            frame["threshold"],
            fraction,
            marker=marker,
            color=COLORS[cohort],
            label=cohort,
            linewidth=1.3,
            markersize=5.0,
        )
        for row in frame.itertuples():
            label = f"{int(row.n_positive)}/{int(row.n_donors_tested)}"
            y_text = row.n_positive / row.n_donors_tested + text_offset
            ax.text(
                row.threshold,
                min(y_text, 1.15),
                label,
                ha="center",
                fontsize=8.0,
                color=COLORS[cohort],
            )
    ax.set_ylim(0, 1.18)
    ax.set_xlabel("Cohort-internal standardised threshold")
    ax.set_ylabel("Positive donor fraction")
    title(ax, "C", "Cut-point sensitivity")
    clean_axis(ax)

    ax = axes[1, 1]
    y = np.arange(len(reference))
    tick_labels = [
        f"{row.cohort}\n{row.comparison.replace('_minus_', ' vs ')}"
        for row in reference.itertuples()
    ]
    ax.scatter(
        reference["mean_unadjusted_difference"],
        y - 0.10,
        color="#9AA5B1",
        s=42,
        label="Unadjusted",
        zorder=3,
    )
    ax.errorbar(
        reference["mean_reference_adjusted_difference"],
        y + 0.10,
        xerr=np.vstack(
            [
                reference["mean_reference_adjusted_difference"]
                - reference["bootstrap_ci_low"],
                reference["bootstrap_ci_high"]
                - reference["mean_reference_adjusted_difference"],
            ]
        ),
        fmt="o",
        color=COLORS["navy"],
        capsize=3,
        label="Broad-cell adjusted",
    )
    ax.set_yticks(y, tick_labels)
    ax.invert_yaxis()
    ax.set_xlabel("FISUS40 difference")
    title(ax, "D", "Independent broad-cell reference")
    clean_axis(ax)

    fig.suptitle(
        "Donor-level spatial enrichment and cut-point sensitivity",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.065),
    )
    save(fig, "Figure5")


def draw_scale_diagram(axis) -> None:
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 4.8)
    axis.axis("off")
    scales = [1, 7, 19, 37]
    centers = [1.35, 3.75, 6.15, 8.75]
    radii = [0.12, 0.25, 0.39, 0.49]
    for x, scale, radius in zip(centers, scales, radii):
        box = FancyBboxPatch(
            (x - 0.72, 2.95),
            1.44,
            0.58,
            boxstyle="round,pad=0.03,rounding_size=0.10",
            linewidth=0.8,
            edgecolor="#6A6A6A",
            facecolor="#EEF3F5",
        )
        axis.add_patch(box)
        axis.text(
            x,
            3.24,
            f"{scale} spot" if scale == 1 else f"{scale} spots",
            ha="center",
            va="center",
            fontsize=8.4,
        )
        for point in [
            (x, 1.75),
            (x - radius, 1.75),
            (x + radius, 1.75),
            (x, 1.75 + radius),
            (x, 1.75 - radius),
        ]:
            axis.add_patch(Circle(point, radius=0.075, color="#6D597A", linewidth=0))
        axis.add_patch(
            Circle(
                (x, 1.75),
                radius=max(radius, 0.12),
                fill=False,
                linewidth=1.1,
                linestyle="--",
                edgecolor="#6D597A",
            )
        )
    for left, right in zip(centers[:-1], centers[1:]):
        axis.add_patch(
            FancyArrowPatch(
                (left + 0.49, 2.30),
                (right - 0.50, 2.30),
                arrowstyle="-|>",
                mutation_scale=10,
                linewidth=0.9,
                color="#777777",
            )
        )
    axis.text(
        5.0,
        4.35,
        "Aggregate raw counts, then recalculate the scores",
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
    )
    axis.text(
        5.0,
        0.55,
        "Raw counts → log1p(CPM) → gene z-score within section → G, C and FISUS40",
        ha="center",
        va="center",
        fontsize=8.4,
        color="#333333",
    )
    title(axis, "A", "Tissue coarsening design", pad=8)


def draw_scale_effect(
    axis,
    summary: pd.DataFrame,
    value: str,
    low: str,
    high: str,
    panel: str,
    panel_title: str,
) -> None:
    x_lookup = {1: 0, 7: 1, 19: 2, 37: 3}
    for cohort in ["GSE270678", "GSE251950"]:
        frame = summary.loc[summary["cohort"].eq(cohort)].sort_values("scale")
        positions = frame["scale"].map(x_lookup).to_numpy(float)
        axis.plot(
            positions,
            frame[value],
            color=COLORS[cohort],
            linewidth=1.35,
            marker="o" if cohort == "GSE270678" else "D",
            markersize=5.0,
            label=cohort,
        )
        axis.errorbar(
            positions,
            frame[value],
            yerr=np.vstack(
                [
                    frame[value] - frame[low],
                    frame[high] - frame[value],
                ]
            ),
            fmt="none",
            ecolor=COLORS[cohort],
            elinewidth=1.0,
            capsize=3,
        )
    axis.axhline(0, color="#777777", linestyle="--", linewidth=0.7)
    axis.set_xticks(range(4), ["1", "7", "19", "37"])
    axis.set_xlabel("Spots per pseudobulk unit")
    axis.set_ylabel("Δjoint FISUS40")
    title(axis, panel, panel_title)
    clean_axis(axis)


def build_figure6() -> None:
    summary = pd.read_csv(
        COARSENING / "coarsening_cohort_summary.tsv", sep="\t"
    )
    donors = pd.read_csv(
        COARSENING / "coarsening_donor_effects.tsv", sep="\t"
    )
    combined = pd.read_csv(
        COARSENING / "coarsening_combined_scale_tests.tsv", sep="\t"
    ).set_index("comparison").loc["local_minus_37"]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.6, 8.6),
        gridspec_kw={"height_ratios": [1.08, 1.0]},
        constrained_layout=True,
    )
    draw_scale_diagram(axes[0, 0])

    ax = axes[0, 1]
    labels = {}
    for position, cohort in zip([0, 1], ["GSE270678", "GSE251950"]):
        local = donors.loc[
            donors["cohort"].eq(cohort) & donors["scale"].eq(1)
        ].set_index("donor")
        coarse = donors.loc[
            donors["cohort"].eq(cohort) & donors["scale"].eq(37)
        ].set_index("donor")
        common = local.index.intersection(coarse.index)
        difference = (
            local.loc[common, "delta_joint"] - coarse.loc[common, "delta_joint"]
        ).to_numpy(float)
        jitter = np.linspace(-0.12, 0.12, len(difference))
        ax.scatter(
            np.full(len(difference), position) + jitter,
            difference,
            s=25,
            color=COLORS[cohort],
            alpha=0.85,
            linewidth=0,
        )
        ax.hlines(
            np.mean(difference),
            position - 0.24,
            position + 0.24,
            color="black",
            linewidth=1.15,
        )
        labels[cohort] = (
            f"{cohort}\n{int((difference > 0).sum())}/{len(difference)} positive"
        )
    ax.axhline(0, color="#777777", linestyle="--", linewidth=0.7)
    ax.set_xticks([0, 1], [labels["GSE270678"], labels["GSE251950"]])
    ax.set_ylabel("Local minus 37-spot Δjoint")
    ax.set_ylim(-0.23, 0.70)
    ax.text(
        0.02,
        0.96,
        (
            f"Stratified mean reduction: "
            f"{combined['delta_scale_stratified_mean']:.3f}\n"
            f"95% CI "
            f"{combined['delta_scale_stratified_ci_low']:.3f}"
            f" to {combined['delta_scale_stratified_ci_high']:.3f}"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        bbox={"facecolor": "white", "edgecolor": "#D8DDE3", "pad": 3.0},
    )
    title(ax, "B", "Within-donor attenuation")
    clean_axis(ax)

    draw_scale_effect(
        axes[1, 0],
        summary,
        "delta_joint_mean",
        "delta_joint_ci_low",
        "delta_joint_ci_high",
        "C",
        "Raw FISUS40 contrast",
    )
    axes[1, 0].set_ylim(-0.18, 0.43)

    draw_scale_effect(
        axes[1, 1],
        summary,
        "composition_adjusted_mean",
        "composition_adjusted_ci_low",
        "composition_adjusted_ci_high",
        "D",
        "Composition-adjusted contrast",
    )
    axes[1, 1].set_ylim(-0.10, 0.12)

    fig.suptitle(
        "Tissue coarsening attenuates the G+C+ association",
        fontsize=12.2,
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=COLORS["GSE270678"],
                marker="o",
                label="GSE270678",
            ),
            Line2D(
                [0],
                [0],
                color=COLORS["GSE251950"],
                marker="D",
                label="GSE251950",
            ),
        ],
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.065),
    )
    save(fig, "Figure6")


def main() -> None:
    configure()
    build_figure5()
    build_figure6()
    print("Built V32 Figures 5 and 6.")


if __name__ == "__main__":
    main()
