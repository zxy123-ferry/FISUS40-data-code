from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr


ROOT = Path(
    os.environ.get(
        "FISUS40_V17_ROOT", "outputs/revision_v17_novelty_20261125"
    )
)
ANA = ROOT / "analysis"
FIG = Path(
    os.environ.get(
        "FISUS40_FIGURE_OUT", Path(__file__).resolve().parent / "output"
    )
)
ADV = Path(
    os.environ.get(
        "FISUS40_ADV_ROOT", "outputs/advanced_drylab_20261125/analysis"
    )
)
V16_FIG = Path(
    os.environ.get(
        "FISUS40_V16_FIGURE_DIR", "outputs/manuscript_v16_FISUS40_20261125/figures"
    )
)

COLORS = {
    "teal": "#2A9D8F",
    "blue": "#457B9D",
    "navy": "#264653",
    "orange": "#E76F51",
    "gold": "#E9C46A",
    "gray": "#8A8A8A",
    "light_gray": "#D7D7D7",
    "green": "#5B8E7D",
}


def setup() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
        }
    )


def save(fig, number, name):
    FIG.mkdir(parents=True, exist_ok=True)
    base = FIG / f"Figure{number}_{name}"
    fig.savefig(base.with_suffix(".png"), dpi=450, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def style(axes):
    for ax in np.ravel(axes):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(width=0.65)


def copy_existing():
    for number, name in [
        (1, "study_design"),
        (2, "coprimary_endpoints"),
        (3, "FOXM1_perturbation_BDI"),
    ]:
        for suffix in [".png", ".pdf"]:
            src = V16_FIG / f"Figure{number}_{name}{suffix}"
            dst = FIG / src.name
            if src.exists():
                dst.write_bytes(src.read_bytes())


def figure4():
    meta = pd.read_csv(ADV / "residual_K_pathway_meta.tsv", sep="\t")
    sensitivity = pd.read_csv(
        ADV / "secretory_UPR_full_composition_sensitivity_cohorts.tsv",
        sep="\t",
    )
    sensitivity = sensitivity[
        ~sensitivity["cohort"].isin(["GSE84437", "GSE208099"])
    ].reset_index(drop=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))
    top = meta.sort_values("estimate_rho", ascending=False).head(15).iloc[::-1]
    colors = [
        COLORS["orange"]
        if pathway == "Protein Secretion"
        else COLORS["teal"]
        if pathway == "Unfolded Protein Response"
        else COLORS["blue"]
        for pathway in top["pathway"]
    ]
    axes[0, 0].barh(top["pathway"], top["estimate_rho"], color=colors)
    axes[0, 0].axvline(0, color="black", linewidth=0.6)
    axes[0, 0].set_xlabel("Residual-K pooled rho")
    axes[0, 0].set_title("A  Hallmark screen: top 15 of 45 tested programmes")

    order = sensitivity["cohort"].tolist()
    axes[0, 1].plot(
        order,
        sensitivity["PS_rho"],
        marker="o",
        color=COLORS["teal"],
        label="Protein Secretion",
    )
    axes[0, 1].plot(
        order,
        sensitivity["UPR_rho"],
        marker="s",
        color=COLORS["blue"],
        label="UPR",
    )
    axes[0, 1].axhline(0, color="black", linewidth=0.5, linestyle="--")
    axes[0, 1].tick_params(axis="x", rotation=55)
    axes[0, 1].set_ylim(bottom=min(-0.1, axes[0, 1].get_ylim()[0]))
    axes[0, 1].set_ylabel("Partial rho")
    axes[0, 1].set_title("B  Nine-cohort composition-adjusted consistency")
    axes[0, 1].legend(frameon=False)

    comp = pd.read_csv(
        ADV / "secretory_UPR_full_composition_sensitivity_meta.tsv", sep="\t"
    )
    labels = {
        "PS": "Protein Secretion",
        "UPR": "UPR",
        "PS_UPR": "Combined",
    }
    for y, (_, row) in enumerate(comp.iterrows()):
        name = labels.get(row["feature"], row["feature"])
        axes[1, 0].errorbar(
            row["estimate_rho"],
            y,
            xerr=[
                [row["estimate_rho"] - row["ci_low"]],
                [row["ci_high"] - row["estimate_rho"]],
            ],
            fmt="o",
            color=[COLORS["teal"], COLORS["blue"], COLORS["orange"]][y],
        )
    axes[1, 0].set_yticks(range(len(comp)), [labels.get(x, x) for x in comp["feature"]])
    axes[1, 0].axvline(0, color="black", linewidth=0.5, linestyle="--")
    axes[1, 0].set_xlabel("Residual-K rho after full composition adjustment")
    axes[1, 0].set_title("C  Composition robustness")

    axes[1, 1].axis("off")
    axes[1, 1].text(
        0.04,
        0.94,
        "Ablation hierarchy",
        fontsize=10,
        fontweight="bold",
        va="top",
    )
    stages = [
        "209 Hallmark secretory/UPR genes",
        "Remove FOXM1 signature, axis, G/C, E2F and MYC overlap",
        "Rank within programme by nine-cohort residual-K effect",
        "Require measurement and direction consistency",
        "Freeze 20 Protein Secretion + 20 UPR genes",
    ]
    y = 0.80
    for index, stage in enumerate(stages):
        color = COLORS["teal"] if index < 2 else COLORS["blue"]
        axes[1, 1].add_patch(
            Rectangle(
                (0.04, y - 0.10),
                0.88,
                0.10,
                facecolor=color,
                alpha=0.16,
                edgecolor="none",
                transform=axes[1, 1].transAxes,
            )
        )
        axes[1, 1].text(
            0.06,
            y - 0.05,
            f"{index + 1}. {stage}",
            va="center",
            transform=axes[1, 1].transAxes,
        )
        y -= 0.145
        if index < len(stages) - 1:
            axes[1, 1].annotate(
                "",
                xy=(0.14, y + 0.035),
                xytext=(0.14, y + 0.085),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=COLORS["gray"]),
                xycoords=axes[1, 1].transAxes,
            )
    axes[1, 1].set_title("D  Data-driven compression and freezing")
    style(axes)
    fig.tight_layout()
    save(fig, 4, "residual_K_program_discovery")


def figure5():
    effect = pd.read_csv(ADV / "FISUS40_frozen_genes.tsv", sep="\t")
    leave = pd.read_csv(ADV / "FISUS40_leave_one_cohort_out_selection.tsv", sep="\t")
    freq = pd.read_csv(
        ADV / "FISUS40_leave_one_cohort_out_gene_frequency.tsv", sep="\t"
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))
    ordered = effect.sort_values("selection_program_rank")
    colors = np.where(
        ordered["program"].eq("Protein Secretion"),
        COLORS["teal"],
        COLORS["blue"],
    )
    axes[0, 0].bar(
        np.arange(len(ordered)),
        ordered["estimate_rho"],
        color=colors,
        width=0.82,
    )
    axes[0, 0].set_xticks(
        np.arange(len(ordered)),
        ordered["gene"],
        rotation=90,
    )
    axes[0, 0].set_ylabel("Discovery residual-K rho")
    axes[0, 0].set_title("A  Frozen FISUS40 genes")

    axes[0, 1].hist(
        effect["estimate_rho"],
        bins=14,
        color=COLORS["gray"],
        alpha=0.7,
        edgecolor="white",
    )
    axes[0, 1].axvline(
        effect["estimate_rho"].median(),
        color=COLORS["orange"],
        linewidth=1.4,
    )
    axes[0, 1].set_xlabel("Gene-level pooled residual-K rho")
    axes[0, 1].set_ylabel("Gene count")
    axes[0, 1].set_title("B  Gene-level effect distribution")

    axes[1, 0].bar(
        leave["left_out_cohort"],
        leave["overlap_with_FISUS40"],
        color=COLORS["teal"],
    )
    axes[1, 0].set_ylim(25, 40)
    axes[1, 0].tick_params(axis="x", rotation=55)
    axes[1, 0].set_ylabel("Overlap / 40")
    axes[1, 0].set_title("C  Leave-one-cohort-out selection")

    freq_top = freq.sort_values(
        "leave_one_out_selection_frequency", ascending=False
    ).head(24).iloc[::-1]
    axes[1, 1].barh(
        freq_top["gene"],
        freq_top["leave_one_out_selection_frequency"],
        color=COLORS["blue"],
    )
    axes[1, 1].set_xlim(0, 1.02)
    axes[1, 1].set_xlabel("Selection frequency")
    axes[1, 1].set_title("D  Stable core genes")
    style(axes)
    fig.tight_layout()
    save(fig, 5, "FISUS40_construction_stability")


def figure6():
    validation = pd.read_csv(ADV / "FISUS_frozen_bulk_validation.tsv", sep="\t")
    null = pd.read_csv(ANA / "expression_matched_nulls.tsv", sep="\t")
    paired = pd.read_csv(
        ADV / "GSE208099_FISUS40_paired_deltas.tsv", sep="\t"
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))
    order = ["GSE84437", "TCGA-STAD", "GSE208099"]
    f40 = validation[validation["signature_size"].eq(40)].set_index("cohort")
    for y, cohort in enumerate(order):
        row = f40.loc[cohort]
        axes[0, 0].errorbar(
            row["rho_full_composition_residual_K"],
            y,
            xerr=[[0], [0]],
            fmt="o",
            color=COLORS["teal"],
        )
        axes[0, 0].text(
            row["rho_full_composition_residual_K"] + 0.01,
            y,
            f"{row['rho_full_composition_residual_K']:.3f}",
            va="center",
        )
    axes[0, 0].set_yticks(range(3), order)
    axes[0, 0].axvline(0, color="black", linewidth=0.5, linestyle="--")
    axes[0, 0].set_xlabel("Residual-K rho")
    axes[0, 0].set_title("A  Frozen FISUS40 in independent bulk cohorts")

    x = np.arange(len(null))
    axes[0, 1].bar(
        x - 0.18,
        null["matched_true_rho"],
        width=0.34,
        color=COLORS["orange"],
        label="FISUS40",
    )
    axes[0, 1].bar(
        x + 0.18,
        null["matched_null_mean"],
        width=0.34,
        yerr=null["matched_null_sd"],
        color=COLORS["light_gray"],
        label="Expression-matched 40 genes",
    )
    axes[0, 1].set_xticks(x, null["cohort"], rotation=25)
    axes[0, 1].set_ylabel("Residual-K rho")
    axes[0, 1].set_title("B  Expression-matched null (2,000 draws)")
    axes[0, 1].legend(frameon=False)

    axes[1, 0].scatter(
        paired["delta_FISUS40"],
        paired["delta_K"],
        color=COLORS["orange"],
        s=28,
    )
    axes[1, 0].axhline(0, color="gray", linewidth=0.5, linestyle="--")
    axes[1, 0].axvline(0, color="gray", linewidth=0.5, linestyle="--")
    axes[1, 0].set_xlabel("Tumour-normal Delta FISUS40")
    axes[1, 0].set_ylabel("Tumour-normal Delta K")
    axes[1, 0].set_title("C  GSE208099 paired validation")

    sizes = validation.pivot(
        index="cohort", columns="signature_size", values="rho_full_composition_residual_K"
    ).loc[order]
    width = 0.23
    for offset, size, color in [
        (-width, 30, COLORS["light_gray"]),
        (0, 40, COLORS["teal"]),
        (width, 50, COLORS["navy"]),
    ]:
        axes[1, 1].bar(
            np.arange(len(order)) + offset,
            sizes[size],
            width=width,
            color=color,
            label=f"FISUS{size}",
        )
    axes[1, 1].set_xticks(np.arange(len(order)), order)
    axes[1, 1].set_ylabel("Residual-K rho")
    axes[1, 1].set_title("D  Frozen size sensitivity")
    axes[1, 1].legend(frameon=False)
    style(axes)
    fig.tight_layout()
    save(fig, 6, "FISUS40_external_validation")


def figure7():
    bdi = pd.read_csv(ADV / "BDI_sample_values.tsv", sep="\t")
    arms = pd.read_csv(ADV / "BDI_arm_specific_tests.tsv", sep="\t")
    pert = pd.read_csv(ANA / "GSE75243_FOXM1_KD_contrasts.tsv", sep="\t")
    epi = pd.read_csv(ANA / "GSE167297_epithelial_celllevel_partial.tsv", sep="\t")
    donor = pd.read_csv(
        ANA / "GSE167297_epithelial_donor_celllevel_tests.tsv", sep="\t"
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))
    groups = ["WT", "Con", "FOXM1_KO"]
    colors = [COLORS["blue"], COLORS["teal"], COLORS["orange"]]
    for index, (group, color) in enumerate(zip(groups, colors)):
        values = bdi.loc[bdi["group"].eq(group), "branch_difference"]
        jitter = np.linspace(-0.06, 0.06, len(values))
        axes[0, 0].scatter(
            np.full(len(values), index) + jitter,
            values,
            color=color,
            s=34,
        )
        axes[0, 0].hlines(
            values.mean(),
            index - 0.18,
            index + 0.18,
            color="black",
            linewidth=1.0,
        )
    axes[0, 0].set_xticks(range(3), ["WT", "Control", "FOXM1 KO"])
    axes[0, 0].axhline(0, color="gray", linewidth=0.5, linestyle="--")
    axes[0, 0].set_ylabel("Branch dissociation index")
    axes[0, 0].set_title("A  Directional branch dissociation")

    primary = arms[arms["n_control"].eq(6)]
    y = np.arange(len(primary))
    axes[0, 1].barh(
        y,
        primary["difference"],
        color=[COLORS["orange"], COLORS["blue"]],
    )
    axes[0, 1].errorbar(
        primary["difference"],
        y,
        xerr=[
            primary["difference"] - primary["bootstrap_ci_low"],
            primary["bootstrap_ci_high"] - primary["difference"],
        ],
        fmt="none",
        ecolor="black",
        linewidth=0.8,
    )
    axes[0, 1].set_yticks(y, ["TF arm", "Metabolic arm"])
    axes[0, 1].axvline(0, color="black", linewidth=0.5)
    axes[0, 1].set_xlabel("KO minus WT/Con")
    axes[0, 1].set_title("B  Arm-specific changes")

    x = np.arange(3)
    selected = pert.set_index("metric").loc[["FISUS40", "TF_arm", "metabolic_arm"]]
    axes[1, 0].bar(
        x,
        selected["difference"],
        color=[COLORS["teal"], COLORS["orange"], COLORS["blue"]],
    )
    axes[1, 0].set_xticks(x, ["FISUS40", "TF arm", "Metabolic arm"])
    axes[1, 0].axhline(0, color="black", linewidth=0.5)
    axes[1, 0].set_ylabel("FOXM1-KD minus SCR")
    axes[1, 0].set_title("C  Independent GSE75243 FOXM1 knockdown")

    axes[1, 1].bar(
        np.arange(len(epi)),
        epi["partial_rho"],
        color=np.where(epi["partial_rho"].ge(0), COLORS["teal"], COLORS["orange"]),
    )
    axes[1, 1].set_xticks(
        np.arange(len(epi)),
        [
            f"{row.donor}-{row.layer[:3]}"
            for row in epi.itertuples(index=False)
        ],
        rotation=65,
    )
    axes[1, 1].axhline(0, color="black", linewidth=0.5)
    axes[1, 1].set_ylabel("Cell-level partial rho")
    axes[1, 1].set_title("D  GSE167297 epithelial compartment")
    axes[1, 1].text(
        0.02,
        0.95,
        f"{int((epi['partial_rho'] > 0).sum())}/{len(epi)} sections positive\n"
        f"{int((donor['mean_partial_rho'] > 0).sum())}/{len(donor)} donors positive",
        transform=axes[1, 1].transAxes,
        va="top",
    )
    style(axes)
    fig.tight_layout()
    save(fig, 7, "perturbation_epithelial_validation")


def figure8():
    sections = pd.read_csv(ANA / "spatial_v17_sections.tsv", sep="\t")
    donors = pd.read_csv(ANA / "spatial_v17_donors.tsv", sep="\t")
    for cohort in ["GSE270678"]:
        d = donors[donors["cohort"].eq(cohort)].sort_values("donor")
        s = sections[sections["cohort"].eq(cohort)]
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))
    x = np.arange(len(d))
    axes[0, 0].plot(x, d["base_rho_mean"], marker="o", color=COLORS["gray"], label="Base")
    axes[0, 0].plot(
        x, d["full_rho_mean"], marker="o", color=COLORS["teal"], label="Full adjustment"
    )
    axes[0, 0].axhline(0, color="black", linewidth=0.5, linestyle="--")
    axes[0, 0].set_xticks(x, d["donor"], rotation=65)
    axes[0, 0].set_ylabel("FISUS40-residual K rho")
    axes[0, 0].set_title("A  GSE270678: 20/20 donors positive")
    axes[0, 0].legend(frameon=False)

    width = 0.25
    axes[0, 1].bar(
        x - width,
        d["base_rho_mean"],
        width,
        color=COLORS["light_gray"],
        label="Base",
    )
    axes[0, 1].bar(
        x,
        d["composition_rho_mean"],
        width,
        color=COLORS["blue"],
        label="Cell composition",
    )
    axes[0, 1].bar(
        x + width,
        d["full_rho_mean"],
        width,
        color=COLORS["teal"],
        label="Composition + ecotype",
    )
    axes[0, 1].set_xticks(x, d["donor"], rotation=65)
    axes[0, 1].set_ylabel("Donor mean rho")
    axes[0, 1].set_title("B  Independence from composition and known ecotypes")
    axes[0, 1].legend(frameon=False)

    axes[1, 0].scatter(
        d["full_rho_mean"],
        d["neighbor_t20_k6_mean"],
        color=COLORS["blue"],
        s=30,
    )
    axes[1, 0].axhline(0, color="black", linewidth=0.5, linestyle="--")
    axes[1, 0].set_xlabel("Full-adjusted residual-K rho")
    axes[1, 0].set_ylabel("Neighbour enrichment")
    axes[1, 0].set_title("C  Local neighbourhood signal")

    loo = []
    for donor in d["donor"]:
        loo.append(d.loc[d["donor"].ne(donor), "full_rho_mean"].median())
    axes[1, 1].plot(x, loo, marker="o", color=COLORS["navy"])
    axes[1, 1].axhline(0, color="black", linewidth=0.5, linestyle="--")
    axes[1, 1].set_xticks(x, d["donor"], rotation=65)
    axes[1, 1].set_ylabel("Median rho after donor omission")
    axes[1, 1].set_title("D  Leave-one-donor-out stability")
    style(axes)
    fig.tight_layout()
    save(fig, 8, "FISUS40_spatial_ecosystem")


def figure9():
    bench = pd.read_csv(ANA / "head_to_head_benchmarks.tsv", sep="\t")
    null = pd.read_csv(ANA / "expression_matched_nulls.tsv", sep="\t")
    selection = pd.read_csv(
        ANA / "selection_aware_null_distribution.tsv", sep="\t"
    )
    selection_summary = pd.read_csv(
        ANA / "selection_aware_null_summary.tsv", sep="\t"
    ).iloc[0]
    cell = pd.read_csv(ANA / "cell_compartment_adjustment.tsv", sep="\t")
    structure = pd.read_csv(ANA / "G_C_bivariate_structure.tsv", sep="\t").iloc[0]
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.8))
    selected_bench = bench[bench["comparison"].isin(
        ["UPR6_2020", "ER8_2022", "ERS9_2026", "ERS289_2026", "UPR_full", "Secretory_UPR_209"]
    )]
    cohorts = ["GSE84437", "TCGA-STAD"]
    comparison_order = [
        "UPR6_2020",
        "ER8_2022",
        "ERS9_2026",
        "ERS289_2026",
        "UPR_full",
        "Secretory_UPR_209",
    ]
    heat = selected_bench.pivot(
        index="comparison",
        columns="cohort",
        values="delta_r2",
    ).reindex(comparison_order)
    im = axes[0, 0].imshow(heat[cohorts].to_numpy(float), cmap="YlGnBu", aspect="auto")
    axes[0, 0].set_xticks(range(len(cohorts)), ["GSE84437", "TCGA-STAD"], rotation=25)
    axes[0, 0].set_yticks(range(len(comparison_order)), comparison_order)
    for row in range(heat.shape[0]):
        for column in range(len(cohorts)):
            value = heat.iloc[row, column]
            axes[0, 0].text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > np.nanmax(heat.to_numpy()) * 0.55 else "black",
                fontsize=7,
            )
    axes[0, 0].set_title("A  Incremental R2 over prior programmes")
    fig.colorbar(im, ax=axes[0, 0], fraction=0.046, pad=0.04)

    partial = selected_bench.pivot(
        index="comparison",
        columns="cohort",
        values="partial_rho_fisus_over_competitor",
    ).reindex(comparison_order)
    x = np.arange(len(comparison_order))
    axes[0, 1].plot(x, partial["GSE84437"], marker="o", color=COLORS["blue"], label="GSE84437")
    axes[0, 1].plot(x, partial["TCGA-STAD"], marker="o", color=COLORS["orange"], label="TCGA-STAD")
    axes[0, 1].set_xticks(x, comparison_order, rotation=65)
    axes[0, 1].set_ylabel("FISUS40 partial rho")
    axes[0, 1].set_title("B  Independent FISUS40 signal")
    axes[0, 1].legend(frameon=False)

    x = np.arange(len(null))
    axes[0, 2].bar(
        x,
        null["matched_null_z"],
        color=COLORS["teal"],
    )
    axes[0, 2].axhline(1.96, color=COLORS["orange"], linewidth=0.8, linestyle="--")
    axes[0, 2].set_xticks(x, null["cohort"], rotation=30)
    axes[0, 2].set_ylabel("z versus matched null")
    axes[0, 2].set_title("C  Expression-matched null")

    axes[1, 0].hist(
        selection["null_meta_rho"].dropna(),
        bins=28,
        color=COLORS["gray"],
        alpha=0.75,
    )
    axes[1, 0].axvline(
        selection_summary["observed_FISUS40_meta_rho"],
        color=COLORS["orange"],
        linewidth=1.4,
    )
    axes[1, 0].set_xlabel("Meta rho after permutation selection")
    axes[1, 0].set_ylabel("Null count")
    axes[1, 0].set_title(
        f"D  Selection-aware null, p={selection_summary['empirical_p']:.3f}"
    )

    cell_subset = cell[
        cell["cohort"].isin(["GSE84437", "TCGA-STAD"])
        & cell["adjustment"].isin(["none", "plasma_plus_chief", "full_cell_markers"])
    ]
    for cohort, color in [("GSE84437", COLORS["blue"]), ("TCGA-STAD", COLORS["orange"])]:
        frame = cell_subset[cell_subset["cohort"].eq(cohort)]
        order = ["none", "plasma_plus_chief", "full_cell_markers"]
        values = [frame.loc[frame["adjustment"].eq(x), "partial_rho"].iloc[0] for x in order]
        axes[1, 1].plot(
            range(3),
            values,
            marker="o",
            color=color,
            label=cohort,
        )
    axes[1, 1].set_xticks(range(3), ["Base", "Plasma + chief", "Full cells"], rotation=20)
    axes[1, 1].set_ylabel("Partial rho")
    axes[1, 1].set_title("E  Cell-compartment adjustment")
    axes[1, 1].legend(frameon=False)

    axes[1, 2].axis("off")
    axes[1, 2].text(
        0.06,
        0.92,
        "G/C state structure",
        fontsize=10,
        fontweight="bold",
        va="top",
    )
    lines = [
        f"Paired samples: {int(structure['n_pairs'])}",
        f"Delta-G / Delta-C correlation: {structure['correlation']:.3f}",
        f"PC1 variance fraction: {structure['PC1_variance_fraction']:.3f}",
        f"PC1 loadings: G={structure['PC1_loading_G']:.3f}, C={structure['PC1_loading_C']:.3f}",
        f"Shared covariance fraction: {structure['shared_covariance_fraction_of_total_gc_variance']:.3f}",
    ]
    for index, text in enumerate(lines):
        axes[1, 2].text(
            0.06,
            0.78 - index * 0.12,
            text,
            fontsize=9,
            va="top",
        )
    axes[1, 2].set_title("F  Co-elevation is a joint state")
    style(axes)
    fig.tight_layout()
    save(fig, 9, "novelty_controls")


def figure10():
    donors = pd.read_csv(ANA / "spatial_v17_donors.tsv", sep="\t")
    sections = pd.read_csv(ANA / "spatial_v17_sections.tsv", sep="\t")
    spots = pd.read_csv(ANA / "spatial_v17_spots.tsv.gz", sep="\t")
    sensitivity = pd.read_csv(
        ANA / "spatial_v17_neighborhood_sensitivity.tsv", sep="\t"
    )
    d = donors[donors["cohort"].eq("GSE251950")].sort_values("donor")
    s = sections[sections["cohort"].eq("GSE251950")]
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 8.2))
    x = np.arange(len(d))
    axes[0, 0].plot(x, d["base_rho_mean"], marker="o", color=COLORS["gray"], label="Base")
    axes[0, 0].plot(x, d["full_rho_mean"], marker="o", color=COLORS["teal"], label="Full")
    axes[0, 0].axhline(0, color="black", linewidth=0.5, linestyle="--")
    axes[0, 0].set_xticks(x, d["donor"], rotation=65)
    axes[0, 0].set_ylabel("FISUS40-residual K rho")
    axes[0, 0].set_title("A  Independent GSE251950: 10/10 donors")
    axes[0, 0].legend(frameon=False)

    width = 0.25
    axes[0, 1].bar(
        x - width,
        d["base_rho_mean"],
        width,
        color=COLORS["light_gray"],
        label="Base",
    )
    axes[0, 1].bar(
        x,
        d["composition_rho_mean"],
        width,
        color=COLORS["blue"],
        label="Composition",
    )
    axes[0, 1].bar(
        x + width,
        d["full_rho_mean"],
        width,
        color=COLORS["teal"],
        label="Composition + ecotype",
    )
    axes[0, 1].set_xticks(x, d["donor"], rotation=65)
    axes[0, 1].set_ylabel("Donor mean rho")
    axes[0, 1].set_title("B  Niche composition adjustment")
    axes[0, 1].legend(frameon=False)

    section = spots[spots["section"].eq("21_00731")]
    axes[0, 2].scatter(
        section["FISUS40"],
        section["full_residual_K"],
        c=COLORS["blue"],
        alpha=0.35,
        s=9,
    )
    slope, intercept = np.polyfit(
        section["FISUS40"], section["full_residual_K"], 1
    )
    xx = np.linspace(section["FISUS40"].min(), section["FISUS40"].max(), 100)
    axes[0, 2].plot(xx, intercept + slope * xx, color=COLORS["orange"], linewidth=1.2)
    axes[0, 2].set_xlabel("FISUS40")
    axes[0, 2].set_ylabel("Full-adjusted residual K")
    axes[0, 2].set_title("C  Representative GSE251950 section")

    sens = sensitivity[sensitivity["cohort"].eq("GSE251950")]
    summary = (
        sens.groupby("neighborhood_definition")["enrichment"]
        .median()
        .reset_index()
    )
    axes[1, 0].barh(
        summary["neighborhood_definition"],
        summary["enrichment"],
        color=[
            COLORS["teal"] if value > 0 else COLORS["orange"]
            for value in summary["enrichment"]
        ],
    )
    axes[1, 0].set_xlabel("Median enrichment")
    axes[1, 0].set_title("D  Neighbourhood sensitivity")

    axes[1, 1].scatter(
        s["spatial_blockshift_rho"],
        -np.log10(np.clip(s["spatial_blockshift_p"], 1e-4, 1)),
        color=COLORS["navy"],
        s=30,
    )
    axes[1, 1].set_ylim(1.2, 3.15)
    axes[1, 1].axhline(-np.log10(0.05), color=COLORS["orange"], linestyle="--", linewidth=0.8)
    axes[1, 1].set_xlabel("Block-shift observed rho")
    axes[1, 1].set_ylabel("-log10(P)")
    axes[1, 1].set_title("E  Spatial-structure null")

    axes[1, 2].axis("off")
    axes[1, 2].text(
        0.05,
        0.92,
        "Spatial evidence hierarchy",
        fontsize=10,
        fontweight="bold",
        va="top",
    )
    text = [
        "GSE270678: 20/20 donors",
        "GSE251950: 10/10 donors",
        "Full adjustment retains rho",
        "Block-shift null preserves local structure",
        "Neighbour enrichment is supportive, not universal",
    ]
    for index, line in enumerate(text):
        axes[1, 2].text(0.05, 0.77 - index * 0.13, line, fontsize=9)
    axes[1, 2].set_title("F  Interpretation")
    style(axes)
    fig.tight_layout()
    save(fig, 10, "independent_spatial_validation")


def contact_sheet() -> None:
    paths = sorted(FIG.glob("Figure*_*.png"))
    paths = [path for path in paths if "contact" not in path.name]
    if not paths:
        return
    columns = 2
    rows = int(np.ceil(len(paths) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(15, rows * 6.2))
    axes = np.ravel(axes)
    for ax, path in zip(axes, paths):
        image = plt.imread(path)
        ax.imshow(image)
        ax.axis("off")
        ax.set_title(path.stem, fontsize=8)
    for ax in axes[len(paths):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "contact_sheet.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    setup()
    copy_existing()
    figure4()
    figure5()
    figure6()
    figure7()
    figure8()
    figure9()
    figure10()
    contact_sheet()


if __name__ == "__main__":
    main()
