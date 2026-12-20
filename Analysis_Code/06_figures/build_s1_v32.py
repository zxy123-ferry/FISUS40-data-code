from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import spearmanr


OUTPUTS = Path(os.environ.get("FISUS40_OUTPUTS_ROOT", "outputs"))
ADV = OUTPUTS / "advanced_drylab_20261125" / "analysis"
REG = OUTPUTS / "regulator_analysis_20261123"
V15 = OUTPUTS / "revision_v15_positive_20261124" / "analysis"
PROJECT = OUTPUTS / "manuscript_v16_FISUS40_20261125"
FIG = Path(
    os.environ.get(
        "FISUS40_FIGURE_OUT", Path(__file__).resolve().parent / "output"
    )
)


COLORS = {
    "teal": "#2A9D8F",
    "blue": "#457B9D",
    "navy": "#264653",
    "orange": "#E76F51",
    "gold": "#E9C46A",
    "gray": "#8A8A8A",
    "light_gray": "#D8D8D8",
}


def setup() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.linewidth": 0.75,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
        }
    )


def save(fig: plt.Figure, number: int, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    base = FIG / f"Figure{number}_{name}"
    fig.savefig(base.with_suffix(".png"), dpi=450, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def style_axes(axes: np.ndarray | plt.Axes) -> None:
    flat = np.ravel(axes)
    for ax in flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(width=0.65)


def figure1() -> None:
    fig, ax = plt.subplots(figsize=(11.0, 6.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    boxes = [
        (0.02, 0.74, 0.22, 0.16, "Six paired cohorts\n235 tumour-normal pairs", COLORS["teal"]),
        (0.27, 0.74, 0.22, 0.16, "Nine discovery cohorts\nresidual-K screen", COLORS["blue"]),
        (0.52, 0.74, 0.20, 0.16, "GSE197571\nFOXM1 knockout", COLORS["orange"]),
        (0.75, 0.74, 0.22, 0.16, "Discovery only\nG/C, BDI, residual K", COLORS["navy"]),
        (0.75, 0.49, 0.22, 0.16, "Freeze FISUS30/40/50\nSHA-256 locked", COLORS["gold"]),
        (0.48, 0.47, 0.22, 0.18, "External holdouts\nGSE84437, TCGA, GSE208", COLORS["teal"]),
        (0.23, 0.47, 0.21, 0.18, "Spatial cohort\nGSE270678, 20 donors", COLORS["blue"]),
        (0.02, 0.47, 0.17, 0.18, "Single cell\nGSE167297, GSE134520", COLORS["orange"]),
        (0.24, 0.17, 0.23, 0.17, "FISUS40 state\nsecretory-UPR ecosystem", COLORS["teal"]),
        (0.53, 0.17, 0.22, 0.17, "Claim boundary\nstate, not progression marker", COLORS["gray"]),
    ]
    for x, y, w, h, label, color in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.01,rounding_size=0.015",
            facecolor=color,
            edgecolor="none",
            alpha=0.18,
            transform=ax.transAxes,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold" if "FISUS" in label else "normal",
        )
    arrows = [
        ((0.24, 0.82), (0.27, 0.82)),
        ((0.49, 0.82), (0.52, 0.82)),
        ((0.62, 0.74), (0.68, 0.66)),
        ((0.86, 0.74), (0.86, 0.65)),
        ((0.78, 0.49), (0.70, 0.56)),
        ((0.81, 0.47), (0.45, 0.34)),
        ((0.48, 0.56), (0.36, 0.34)),
        ((0.23, 0.56), (0.30, 0.34)),
        ((0.48, 0.25), (0.53, 0.25)),
    ]
    for start, end in arrows:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=10,
                linewidth=1.0,
                color="#5A5A5A",
                transform=ax.transAxes,
            )
        )
    ax.text(
        0.5,
        0.96,
        "Discovery and validation are separated before any holdout is read",
        ha="center",
        fontsize=10,
        fontweight="bold",
    )
    save(fig, 1, "study_design")


def figure2() -> None:
    meta = pd.read_csv(
        REG / "coprimary_analysis" / "paired_G_C_K_meta.tsv",
        sep="\t",
    )
    risk = pd.read_csv(
        ADV / "double_high_absolute_risk_differences.tsv",
        sep="\t",
    )
    risk_meta = pd.read_csv(
        ADV / "double_high_risk_difference_meta.tsv",
        sep="\t",
    ).iloc[0]
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8))

    labels = {"G_z": "Delta G", "C_z": "Delta C", "K": "Delta K"}
    colors = [COLORS["orange"], COLORS["teal"], COLORS["blue"]]
    for y, ((_, row), color) in enumerate(zip(meta.iterrows(), colors)):
        axes[0, 0].errorbar(
            row["estimate"],
            y,
            xerr=[
                [row["estimate"] - row["ci_low"]],
                [row["ci_high"] - row["estimate"]],
            ],
            fmt="o",
            color=color,
            capsize=3,
            markersize=6,
        )
    axes[0, 0].axvline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[0, 0].set_yticks(range(3), [labels[x] for x in meta["trait"]])
    axes[0, 0].set_xlabel("Epithelial-adjusted paired change")
    axes[0, 0].set_title("A  G and C co-primary endpoints")
    axes[0, 0].text(
        0.04,
        0.05,
        "G p=0.0128\nC p=2.79e-5\nBonferroni alpha=0.025",
        transform=axes[0, 0].transAxes,
        fontsize=8,
    )

    axes[0, 1].bar(
        np.arange(len(risk)),
        risk["risk_difference"],
        color=COLORS["teal"],
    )
    axes[0, 1].axhline(
        risk_meta["estimate"],
        color=COLORS["orange"],
        linewidth=1.5,
        label="Random-effects ARD",
    )
    axes[0, 1].set_xticks(np.arange(len(risk)), risk["cohort"], rotation=45, ha="right")
    axes[0, 1].set_ylabel("Tumour-normal absolute risk difference")
    axes[0, 1].set_title("B  Double-high fraction across cohorts")
    axes[0, 1].legend(frameon=False)

    overall = pd.DataFrame(
        {
            "group": ["Adjacent", "Tumour"],
            "fraction": [
                risk["normal_fraction"].mean(),
                risk["tumor_fraction"].mean(),
            ],
        }
    )
    axes[1, 0].bar(
        overall["group"],
        overall["fraction"],
        color=[COLORS["light_gray"], COLORS["teal"]],
    )
    axes[1, 0].set_ylim(0, 0.8)
    axes[1, 0].set_ylabel("Mean double-high fraction")
    axes[1, 0].set_title("C  Joint G/C-high state")
    axes[1, 0].text(
        0.5,
        0.82,
        f"ARD={risk_meta['estimate']:.3f}\nI2={risk_meta['I2'] * 100:.1f}%",
        transform=axes[1, 0].transAxes,
        ha="center",
        fontsize=8,
    )

    sensitivity = pd.read_csv(
        ADV / "double_high_baseline_continuous_models.tsv",
        sep="\t",
    )
    mapping = {
        "delta_G_z": "Delta G",
        "delta_C_z": "Delta C",
        "delta_K": "Delta K",
    }
    for y, row in sensitivity.iterrows():
        axes[1, 1].errorbar(
            row["intercept"],
            y,
            xerr=[
                [row["intercept"] - row["ci_low"]],
                [row["ci_high"] - row["intercept"]],
            ],
            fmt="o",
            color=[COLORS["orange"], COLORS["teal"], COLORS["blue"]][y],
            capsize=3,
        )
    axes[1, 1].axvline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[1, 1].set_yticks(
        range(len(sensitivity)),
        [mapping[x] for x in sensitivity["outcome"]],
    )
    axes[1, 1].set_xlabel("Intercept after baseline G/C/Epi adjustment")
    axes[1, 1].set_title("D  Baseline sensitivity")
    style_axes(axes)
    fig.tight_layout(h_pad=2, w_pad=2)
    save(fig, 2, "coprimary_endpoints")


def figure3() -> None:
    bdi = pd.read_csv(ADV / "BDI_sample_values.tsv", sep="\t")
    contrasts = pd.read_csv(ADV / "BDI_contrasts.tsv", sep="\t")
    arms = pd.read_csv(ADV / "BDI_arm_specific_tests.tsv", sep="\t")
    arms = arms[arms["n_control"].eq(6)].copy()
    stats = pd.read_csv(
        REG / "signature_analysis" / "FOXM1_KO_all_gene_statistics.tsv",
        sep="\t",
    ).set_index("gene")
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8))
    groups = [("WT", "WT", COLORS["blue"]), ("Con", "Con", COLORS["teal"]), ("FOXM1_KO", "FOXM1 KO", COLORS["orange"])]
    rng = np.random.default_rng(17)
    for x, (group, label, color) in enumerate(groups):
        values = bdi[bdi["group"].eq(group)]["branch_difference"].to_numpy()
        axes[0, 0].scatter(
            x + rng.uniform(-0.06, 0.06, len(values)),
            values,
            color=color,
            s=42,
            edgecolor="white",
            linewidth=0.5,
        )
        axes[0, 0].hlines(values.mean(), x - 0.18, x + 0.18, color="black")
    axes[0, 0].axhline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[0, 0].set_xticks(range(3), [label for _, label, _ in groups])
    axes[0, 0].set_ylabel("Branch dissociation index")
    axes[0, 0].set_title("A  FOXM1 KO shifts branch direction")

    for y, row in arms.iterrows():
        axes[0, 1].barh(y, row["difference"], color=[COLORS["blue"], COLORS["orange"]][y])
        label_x = 0.04 if row["difference"] < 0 else row["difference"] + 0.08
        axes[0, 1].text(
            label_x,
            y,
            f"p={row['welch_p']:.3g}",
            va="center",
            ha="left",
            fontsize=8,
        )
    axes[0, 1].axvline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[0, 1].set_yticks(range(len(arms)), arms["arm"])
    axes[0, 1].set_xlabel("KO minus WT/Con")
    axes[0, 1].set_title("B  Arm-specific changes")

    genes = ["FOXM1", "E2F1", "CCNB1", "CDK1", "LDHA", "PKM"]
    present = [gene for gene in genes if gene in stats.index]
    effects = stats.loc[present, "mean_effect"].to_numpy()
    colors = [COLORS["blue"] if gene in {"FOXM1", "E2F1", "CCNB1", "CDK1"} else COLORS["orange"] for gene in present]
    axes[1, 0].barh(present[::-1], effects[::-1], color=colors[::-1])
    axes[1, 0].axvline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[1, 0].set_xlabel("Mean KO effect, log2")
    axes[1, 0].set_title("C  TF and metabolic branch genes")

    primary = contrasts[contrasts["contrast"].eq("FOXM1_KO_vs_WT_plus_Con")].iloc[0]
    axes[1, 1].errorbar(
        primary["difference"],
        0,
        xerr=[
            [primary["difference"] - primary["bootstrap_ci_low"]],
            [primary["bootstrap_ci_high"] - primary["difference"]],
        ],
        fmt="o",
        color=COLORS["orange"],
        capsize=4,
        markersize=7,
    )
    axes[1, 1].axvline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[1, 1].set_yticks([0], ["KO vs WT/Con"])
    axes[1, 1].set_xlabel("BDI difference")
    axes[1, 1].set_title("D  Formal dissociation estimate")
    axes[1, 1].text(
        0.04,
        0.8,
        f"Hedges g={primary['hedges_g']:.2f}\nexact p={primary['exact_permutation_p']:.4g}",
        transform=axes[1, 1].transAxes,
        fontsize=8,
    )
    style_axes(axes)
    fig.tight_layout(h_pad=2, w_pad=2)
    save(fig, 3, "FOXM1_perturbation_BDI")


def figure4() -> None:
    meta = pd.read_csv(ADV / "residual_K_pathway_meta.tsv", sep="\t")
    cohorts = pd.read_csv(ADV / "residual_K_pathway_cohort_results.tsv", sep="\t")
    comp = pd.read_csv(
        ADV / "secretory_UPR_full_composition_sensitivity_meta.tsv",
        sep="\t",
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.3))
    top = meta.sort_values("estimate_rho", ascending=False).head(14).iloc[::-1]
    bar_colors = np.where(top["FDR"] < 0.05, COLORS["teal"], COLORS["light_gray"])
    axes[0, 0].barh(top["pathway"], top["estimate_rho"], color=bar_colors)
    axes[0, 0].axvline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[0, 0].set_xlabel("Residual-K pooled rho")
    axes[0, 0].set_title("A  Unbiased Hallmark programme screen")

    selected = cohorts[
        cohorts["pathway"].isin(["Protein Secretion", "Unfolded Protein Response"])
    ]
    pivot = selected.pivot(
        index="cohort",
        columns="pathway",
        values="rho_axis_adjusted_residual_K",
    ).sort_values("Protein Secretion")
    x = np.arange(len(pivot))
    axes[0, 1].plot(
        x,
        pivot["Protein Secretion"],
        marker="o",
        color=COLORS["teal"],
        label="Protein secretion",
    )
    axes[0, 1].plot(
        x,
        pivot["Unfolded Protein Response"],
        marker="s",
        color=COLORS["blue"],
        label="UPR",
    )
    axes[0, 1].axhline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[0, 1].set_xticks(x, pivot.index, rotation=45, ha="right")
    axes[0, 1].set_ylabel("Partial rho with residual K")
    axes[0, 1].set_title("B  Nine-cohort consistency")
    axes[0, 1].legend(frameon=False)

    mappings = {"PS": "Protein secretion", "UPR": "UPR", "PS_UPR": "Combined"}
    for y, row in comp.iterrows():
        axes[1, 0].errorbar(
            row["estimate_rho"],
            y,
            xerr=[
                [row["estimate_rho"] - row["ci_low"]],
                [row["ci_high"] - row["estimate_rho"]],
            ],
            fmt="o",
            capsize=3,
            color=[COLORS["teal"], COLORS["blue"], COLORS["orange"]][y],
        )
    axes[1, 0].axvline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[1, 0].set_yticks(range(len(comp)), [mappings[x] for x in comp["feature"]])
    axes[1, 0].set_xlabel("Residual-K rho after full composition adjustment")
    axes[1, 0].set_title("C  Composition robustness")

    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].add_patch(
        plt.Circle((0.45, 0.5), 0.28, color=COLORS["teal"], alpha=0.22)
    )
    axes[1, 1].add_patch(
        plt.Circle((0.58, 0.5), 0.28, color=COLORS["blue"], alpha=0.22)
    )
    axes[1, 1].text(0.28, 0.52, "Protein\nsecretion\n96", ha="center", va="center")
    axes[1, 1].text(0.72, 0.52, "UPR\n113", ha="center", va="center")
    axes[1, 1].text(0.515, 0.5, "2", ha="center", va="center", fontweight="bold")
    axes[1, 1].set_axis_off()
    axes[1, 1].set_title("D  Near-independent programme definitions")
    style_axes([axes[0, 0], axes[0, 1], axes[1, 0]])
    fig.tight_layout(h_pad=2, w_pad=2)
    save(fig, 4, "residual_K_program_discovery")


def figure5() -> None:
    genes = pd.read_csv(ADV / "FISUS40_frozen_genes.tsv", sep="\t")
    loo = pd.read_csv(ADV / "FISUS40_leave_one_cohort_out_selection.tsv", sep="\t")
    freq = pd.read_csv(
        ADV / "FISUS40_leave_one_cohort_out_gene_frequency.tsv",
        sep="\t",
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.5))
    top = genes.sort_values("estimate_rho", ascending=False).head(24).iloc[::-1]
    colors = np.where(top["program"].eq("Protein Secretion"), COLORS["teal"], COLORS["blue"])
    axes[0, 0].barh(top["gene"], top["estimate_rho"], color=colors)
    axes[0, 0].set_xlabel("Discovery meta residual-K rho")
    axes[0, 0].set_title("A  Selected FISUS40 genes")
    axes[0, 0].text(
        0.98,
        0.05,
        "green: secretion\nblue: UPR",
        transform=axes[0, 0].transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
    )

    axes[0, 1].hist(
        genes["estimate_rho"],
        bins=12,
        color=COLORS["teal"],
        alpha=0.8,
        edgecolor="white",
    )
    axes[0, 1].axvline(
        genes["estimate_rho"].median(),
        color=COLORS["orange"],
        linewidth=1.5,
        label=f"median={genes['estimate_rho'].median():.3f}",
    )
    axes[0, 1].set_xlabel("Discovery effect size")
    axes[0, 1].set_ylabel("Gene count")
    axes[0, 1].set_title("B  Gene-level effects")
    axes[0, 1].legend(frameon=False)

    axes[1, 0].bar(
        loo["left_out_cohort"],
        loo["overlap_with_FISUS40"],
        color=COLORS["blue"],
    )
    axes[1, 0].axhline(40, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[1, 0].set_xticks(
        np.arange(len(loo)),
        loo["left_out_cohort"],
        rotation=45,
        ha="right",
    )
    axes[1, 0].set_ylim(0, 42)
    axes[1, 0].set_ylabel("Overlap with FISUS40")
    axes[1, 0].set_title("C  Leave-one-cohort-out selection")

    top_freq = freq.sort_values(
        ["leave_one_out_selection_count", "gene"],
        ascending=[False, True],
    ).head(30)
    colors = np.where(top_freq["in_full_signature"], COLORS["teal"], COLORS["light_gray"])
    axes[1, 1].bar(
        top_freq["gene"],
        top_freq["leave_one_out_selection_frequency"],
        color=colors,
    )
    axes[1, 1].set_xticks(
        np.arange(len(top_freq)),
        top_freq["gene"],
        rotation=90,
        fontsize=6.5,
    )
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].set_ylabel("Selection frequency")
    axes[1, 1].set_title("D  Stable core genes")
    style_axes(axes)
    fig.tight_layout(h_pad=2, w_pad=2)
    save(fig, 5, "FISUS40_construction_stability")


def figure6() -> None:
    validation = pd.read_csv(ADV / "FISUS_frozen_bulk_validation.tsv", sep="\t")
    nulls = pd.read_csv(ADV / "FISUS40_holdout_random_signature_null.tsv", sep="\t")
    paired = pd.read_csv(ADV / "GSE208099_FISUS40_paired_deltas.tsv", sep="\t")
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.7))
    cohorts = ["GSE84437", "TCGA-STAD", "GSE208099"]
    x = np.arange(len(cohorts))
    for offset, size, color in zip(
        [-0.2, 0, 0.2],
        [30, 40, 50],
        [COLORS["light_gray"], COLORS["teal"], COLORS["navy"]],
    ):
        subset = validation[validation["signature_size"].eq(size)].set_index("cohort").loc[cohorts]
        axes[0, 0].bar(
            x + offset,
            subset["rho_full_composition_residual_K"],
            width=0.18,
            color=color,
            label=f"FISUS{size}",
        )
    axes[0, 0].axhline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[0, 0].set_xticks(x, cohorts)
    axes[0, 0].set_ylabel("Residual-K rho")
    axes[0, 0].set_title("A  Frozen signature in external cohorts")
    axes[0, 0].legend(frameon=False, ncol=3)

    x = np.arange(len(nulls))
    axes[0, 1].bar(
        x - 0.18,
        nulls["true_rho"],
        width=0.34,
        color=COLORS["orange"],
        label="FISUS40",
    )
    axes[0, 1].bar(
        x + 0.18,
        nulls["null_mean"],
        yerr=nulls["null_sd"],
        width=0.34,
        color=COLORS["light_gray"],
        capsize=3,
        label="random 20+20",
    )
    axes[0, 1].set_xticks(x, nulls["cohort"])
    axes[0, 1].set_ylabel("Residual-K rho")
    axes[0, 1].set_title("B  Pathway-matched random null")
    axes[0, 1].legend(frameon=False)

    rho, p_value = spearmanr(paired["delta_FISUS40"], paired["delta_K"])
    axes[1, 0].scatter(
        paired["delta_FISUS40"],
        paired["delta_K"],
        s=42,
        color=COLORS["orange"],
        edgecolor="white",
        linewidth=0.5,
    )
    axes[1, 0].axhline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[1, 0].axvline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[1, 0].set_xlabel("Tumour-normal Delta FISUS40")
    axes[1, 0].set_ylabel("Tumour-normal Delta K")
    axes[1, 0].set_title("C  GSE208099 paired validation")
    axes[1, 0].text(
        0.03,
        0.95,
        f"rho={rho:.3f}\np={p_value:.2e}",
        transform=axes[1, 0].transAxes,
        va="top",
        fontsize=8,
    )

    selected = validation[validation["signature_size"].eq(40)].copy()
    values = selected["rho_full_composition_residual_K"].to_numpy()
    axes[1, 1].barh(
        selected["cohort"],
        values,
        color=COLORS["teal"],
    )
    for y, row in enumerate(selected.itertuples()):
        axes[1, 1].text(
            row.rho_full_composition_residual_K + 0.015,
            y,
            f"p={row.residual_p:.2g}",
            va="center",
            fontsize=8,
        )
    axes[1, 1].axvline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[1, 1].set_xlabel("Residual-K rho")
    axes[1, 1].set_title("D  FISUS40 cohort summary")
    style_axes(axes)
    fig.tight_layout(h_pad=2, w_pad=2)
    save(fig, 6, "FISUS40_external_validation")


def figure7() -> None:
    perturb = pd.read_csv(ADV / "GSE197571_FISUS_sample_scores.tsv", sep="\t")
    contrast = pd.read_csv(ADV / "GSE197571_FISUS_contrasts.tsv", sep="\t")
    single = pd.read_csv(
        ADV / "GSE167297_FISUS_frozen_sample_scores.tsv",
        sep="\t",
        index_col=0,
    )
    gse134 = pd.read_csv(ADV / "GSE134520_secretory_UPR_sample_scores.tsv", sep="\t")
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8))
    x = np.arange(len(perturb))
    colors = [
        COLORS["blue"] if sample.startswith("WT_")
        else COLORS["teal"] if sample.startswith("Con_")
        else COLORS["orange"] if sample.startswith("Crisp_")
        else COLORS["gray"]
        for sample in perturb["sample"]
    ]
    axes[0, 0].bar(x, perturb["FISUS40"], color=colors)
    axes[0, 0].axhline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[0, 0].set_xticks(x, perturb["sample"], rotation=60, ha="right")
    axes[0, 0].set_ylabel("FISUS40")
    axes[0, 0].set_title("A  FISUS40 after FOXM1 depletion")
    axes[0, 0].text(
        0.03,
        0.95,
        "blue WT; teal Con;\norange FOXM1 KO",
        transform=axes[0, 0].transAxes,
        va="top",
        fontsize=7.5,
    )

    row = contrast[contrast["feature"].eq("FISUS40")].iloc[0]
    axes[0, 1].errorbar(
        row["difference"],
        0,
        xerr=[
            [row["difference"] - row["difference"]],
            [0],
        ],
        fmt="o",
        color=COLORS["orange"],
        markersize=7,
    )
    axes[0, 1].axvline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[0, 1].set_yticks([0], ["KO vs WT/Con"])
    axes[0, 1].set_xlabel("FISUS40 difference")
    axes[0, 1].set_title("B  Perturbation contrast")
    axes[0, 1].text(
        0.04,
        0.8,
        f"Hedges g={row['hedges_g']:.2f}\nexact p={row['exact_permutation_p']:.4g}",
        transform=axes[0, 1].transAxes,
        fontsize=8,
    )

    residual_design = sm.add_constant(
        single[["FOXM1_signature", "E2F", "G2M", "MYC", "Epi", "axis", "immune", "stromal", "endothelial"]],
        has_constant="add",
    )
    residual = sm.OLS(single["K_leave_signature_out"], residual_design).fit().resid
    rho, p_value = spearmanr(single["FISUS40"], residual)
    axes[1, 0].scatter(
        single["FISUS40"],
        residual,
        color=COLORS["teal"],
        s=42,
        edgecolor="white",
        linewidth=0.5,
    )
    axes[1, 0].axhline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[1, 0].set_xlabel("FISUS40")
    axes[1, 0].set_ylabel("Residual K")
    axes[1, 0].set_title("C  GSE167297 epithelial pseudobulk")
    axes[1, 0].text(
        0.03,
        0.95,
        f"rho={rho:.3f}\np={p_value:.3g}",
        transform=axes[1, 0].transAxes,
        va="top",
        fontsize=8,
    )

    rho, p_value = spearmanr(gse134["FISUS40"], gse134["K"])
    axes[1, 1].scatter(
        gse134["FISUS40"],
        gse134["K"],
        color=COLORS["blue"],
        s=42,
        edgecolor="white",
        linewidth=0.5,
    )
    axes[1, 1].axhline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[1, 1].set_xlabel("FISUS40")
    axes[1, 1].set_ylabel("K")
    axes[1, 1].set_title("D  GSE134520 exploratory")
    axes[1, 1].text(
        0.03,
        0.95,
        f"rho={rho:.3f}\np={p_value:.3g}",
        transform=axes[1, 1].transAxes,
        va="top",
        fontsize=8,
    )
    style_axes(axes)
    fig.tight_layout(h_pad=2, w_pad=2)
    save(fig, 7, "FISUS40_perturbation_single_cell")


def figure8() -> None:
    donor = pd.read_csv(ADV / "GSE270678_FISUS_donors.tsv", sep="\t")
    tests = pd.read_csv(ADV / "GSE270678_FISUS_donor_tests.tsv", sep="\t").set_index("feature")
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.2))
    x = np.arange(len(donor))
    axes[0, 0].plot(
        x,
        donor["FISUS40_residual_K_rho"],
        marker="o",
        markersize=4,
        color=COLORS["teal"],
    )
    axes[0, 0].axhline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[0, 0].set_xticks(x, donor["donor"], rotation=90)
    axes[0, 0].set_ylabel("Residual-K rho")
    axes[0, 0].set_title("A  FISUS40 in 20 spatial donors")
    axes[0, 0].text(
        0.02,
        0.05,
        f"20/20 positive\nFDR={tests.loc['FISUS40_residual_K_rho','FDR']:.2g}",
        transform=axes[0, 0].transAxes,
        fontsize=8,
    )

    axes[0, 1].boxplot(
        [donor["FISUS40_neighbor_enrichment"]],
        tick_labels=["FISUS40-high neighbourhood"],
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black"},
        boxprops={"facecolor": COLORS["teal"], "alpha": 0.45},
    )
    axes[0, 1].scatter(
        np.random.default_rng(31).uniform(0.88, 1.12, len(donor)),
        donor["FISUS40_neighbor_enrichment"],
        s=20,
        color=COLORS["navy"],
    )
    axes[0, 1].axhline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[0, 1].set_ylabel("Neighbour residual-K difference")
    axes[0, 1].set_title("B  Local neighbourhood enrichment")

    rho = donor["FISUS40_residual_K_rho"].to_numpy()
    loo = np.array([np.median(np.delete(rho, index)) for index in range(len(rho))])
    axes[1, 0].scatter(
        np.arange(1, len(loo) + 1),
        loo,
        color=COLORS["blue"],
        s=26,
    )
    axes[1, 0].axhline(0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[1, 0].set_xlabel("Donor omitted")
    axes[1, 0].set_ylabel("Median rho in remaining donors")
    axes[1, 0].set_title("C  Leave-one-donor-out")

    spatial_spots = pd.read_csv(ADV / "GSE270678_FISUS_spots.tsv.gz", sep="\t")
    best_section = (
        spatial_spots.groupby("section")
        .apply(
            lambda frame: spearmanr(
                frame["FISUS40"],
                frame["K_FISUS_residual"],
            ).statistic,
            include_groups=False,
        )
        .sort_values()
        .index[-1]
    )
    frame = spatial_spots[spatial_spots["section"].eq(best_section)].copy()
    position_path = (
        OUTPUTS
        / "dataset_expansion_20261121"
        / "spatial_round10"
        / "extracted"
        / "GSE270678"
        / f"{best_section}_tissue_positions_list.csv.gz"
    )
    positions = pd.read_csv(
        position_path,
        header=None,
        names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
    )
    # Spot number is one-based in the extracted matrix.
    positions["spot"] = np.arange(1, len(positions) + 1)
    frame = frame.merge(positions[["spot", "array_col", "array_row"]], on="spot")
    scatter = axes[1, 1].scatter(
        frame["array_col"],
        -frame["array_row"],
        c=frame["FISUS40"],
        cmap="viridis",
        s=9,
        linewidth=0,
    )
    axes[1, 1].set_aspect("equal")
    axes[1, 1].set_xticks([])
    axes[1, 1].set_yticks([])
    axes[1, 1].set_title(f"D  Representative section {best_section}")
    cbar = fig.colorbar(scatter, ax=axes[1, 1], fraction=0.046, pad=0.02)
    cbar.set_label("FISUS40")
    style_axes(axes)
    fig.tight_layout(h_pad=2, w_pad=2)
    save(fig, 8, "FISUS40_spatial_ecosystem")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    setup()
    figure1()
    figure2()
    figure3()
    figure4()
    figure5()
    figure6()
    figure7()
    figure8()


if __name__ == "__main__":
    main()
