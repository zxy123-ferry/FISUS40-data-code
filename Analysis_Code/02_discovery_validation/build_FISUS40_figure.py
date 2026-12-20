from __future__ import annotations
import os

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/advanced_drylab_20261125"))
ANALYSIS = ROOT / "analysis"
FIGURES = ROOT / "figures"


def jitter(values: np.ndarray, width: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return values + rng.uniform(-width, width, len(values))


def main() -> None:
    genes = pd.read_csv(ANALYSIS / "FISUS40_frozen_genes.tsv", sep="\t")
    validation = pd.read_csv(ANALYSIS / "FISUS_frozen_bulk_validation.tsv", sep="\t")
    nulls = pd.read_csv(ANALYSIS / "FISUS40_holdout_random_signature_null.tsv", sep="\t")
    loo = pd.read_csv(
        ANALYSIS / "FISUS40_leave_one_cohort_out_selection.tsv",
        sep="\t",
    )
    frequency = pd.read_csv(
        ANALYSIS / "FISUS40_leave_one_cohort_out_gene_frequency.tsv",
        sep="\t",
    )
    paired = pd.read_csv(ANALYSIS / "GSE208099_FISUS40_paired_deltas.tsv", sep="\t")
    spatial = pd.read_csv(ANALYSIS / "GSE270678_FISUS_donors.tsv", sep="\t")
    spatial_tests = pd.read_csv(
        ANALYSIS / "GSE270678_FISUS_donor_tests.tsv",
        sep="\t",
    ).set_index("feature")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )
    fig, axes = plt.subplots(3, 2, figsize=(11.0, 11.0))

    # A: selected genes
    top = genes.sort_values("estimate_rho", ascending=False).head(24).iloc[::-1]
    colors = np.where(top["program"].eq("Protein Secretion"), "#2A9D8F", "#457B9D")
    axes[0, 0].barh(top["gene"], top["estimate_rho"], color=colors)
    axes[0, 0].set_xlabel("Discovery meta partial rho")
    axes[0, 0].set_title("A  Frozen 40-gene FISUS composition")
    axes[0, 0].text(
        0.97,
        0.05,
        "green: secretion\nblue: UPR",
        transform=axes[0, 0].transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
    )

    # B: size sensitivity in holdouts
    cohorts = ["GSE84437", "TCGA-STAD", "GSE208099"]
    x = np.arange(len(cohorts))
    for offset, size, color in zip([-0.18, 0.0, 0.18], [30, 40, 50], ["#B7C9D3", "#2A9D8F", "#1D4E89"]):
        subset = validation[
            validation["signature_size"].eq(size)
        ].set_index("cohort").loc[cohorts]
        axes[0, 1].bar(
            x + offset,
            subset["rho_full_composition_residual_K"],
            width=0.17,
            color=color,
            label=f"{size} genes",
        )
    axes[0, 1].axhline(0, color="#777777", linestyle="--", linewidth=0.8)
    axes[0, 1].set_xticks(x, cohorts)
    axes[0, 1].set_ylabel("Residual-K rho")
    axes[0, 1].set_title("B  Frozen size sensitivity in holdouts")
    axes[0, 1].legend(frameon=False, ncol=3, loc="upper left")

    # C: holdout signature vs random same-programme sets
    x = np.arange(len(nulls))
    axes[1, 0].bar(
        x - 0.15,
        nulls["true_rho"],
        width=0.3,
        color="#E76F51",
        label="FISUS40",
    )
    axes[1, 0].bar(
        x + 0.15,
        nulls["null_mean"],
        width=0.3,
        yerr=nulls["null_sd"],
        color="#B8B8B8",
        capsize=3,
        label="random 20+20 genes",
    )
    axes[1, 0].set_xticks(x, nulls["cohort"])
    axes[1, 0].set_ylabel("Residual-K rho")
    axes[1, 0].set_title("C  Holdout control against pathway-matched null")
    axes[1, 0].legend(frameon=False, loc="upper right")

    # D: leave-one-cohort-out stability
    freq = frequency.sort_values(
        ["leave_one_out_selection_count", "gene"],
        ascending=[False, True],
    ).head(40)
    colors = np.where(
        freq["in_full_signature"],
        "#2A9D8F",
        "#B8B8B8",
    )
    axes[1, 1].bar(
        np.arange(len(freq)),
        freq["leave_one_out_selection_frequency"],
        color=colors,
    )
    axes[1, 1].set_xticks(np.arange(len(freq)), freq["gene"], rotation=90, fontsize=6.5)
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].set_ylabel("LOO selection frequency")
    axes[1, 1].set_title(
        f"D  Stability: mean overlap {loo['overlap_with_FISUS40'].mean():.1f}/40"
    )

    # E: spatial donors
    x = np.arange(len(spatial))
    for feature, color, marker, label in [
        ("FISUS30_residual_K_rho", "#A9CBBF", "o", "30"),
        ("FISUS40_residual_K_rho", "#2A9D8F", "s", "40"),
        ("FISUS50_residual_K_rho", "#1D4E89", "^", "50"),
    ]:
        axes[2, 0].plot(
            x,
            spatial[feature],
            marker=marker,
            markersize=3.5,
            linewidth=0.8,
            color=color,
            label=f"FISUS{label}",
        )
    axes[2, 0].axhline(0, color="#777777", linestyle="--", linewidth=0.8)
    axes[2, 0].set_xticks(x, spatial["donor"], rotation=90, fontsize=6.5)
    axes[2, 0].set_ylabel("Residual-K rho")
    axes[2, 0].set_title("E  Spatial donor replication of frozen score")
    axes[2, 0].legend(frameon=False, ncol=3, loc="upper left")

    # F: GSE208099 paired change
    rho, p_value = spearmanr(paired["delta_FISUS40"], paired["delta_K"])
    axes[2, 1].scatter(
        paired["delta_FISUS40"],
        paired["delta_K"],
        s=40,
        color="#E76F51",
        edgecolor="white",
        linewidth=0.5,
    )
    axes[2, 1].axhline(0, color="#777777", linestyle="--", linewidth=0.7)
    axes[2, 1].axvline(0, color="#777777", linestyle="--", linewidth=0.7)
    axes[2, 1].set_xlabel("Tumour-normal ΔFISUS40")
    axes[2, 1].set_ylabel("Tumour-normal ΔK")
    axes[2, 1].set_title("F  Independent paired cohort")
    axes[2, 1].text(
        0.03,
        0.96,
        f"rho={rho:.3f}\np={p_value:.2g}",
        transform=axes[2, 1].transAxes,
        va="top",
        fontsize=8,
    )

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(width=0.6)
    fig.tight_layout(h_pad=1.8, w_pad=2.2)
    png = FIGURES / "Figure13_FISUS40_frozen_signature.png"
    pdf = FIGURES / "Figure13_FISUS40_frozen_signature.pdf"
    fig.savefig(png, dpi=450, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(png)
    print(pdf)


if __name__ == "__main__":
    main()
