from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


CODE_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = Path(
    os.environ.get(
        "FISUS40_CLINICAL_DATA", CODE_ROOT / "Source_Data" / "Clinical"
    )
)
FIGURES = Path(
    os.environ.get(
        "FISUS40_FIGURE_OUT", Path(__file__).resolve().parent / "output"
    )
)
FIGURES.mkdir(parents=True, exist_ok=True)

COLORS = {
    "navy": "#183B56",
    "teal": "#1B7F79",
    "orange": "#D97732",
    "red": "#B84C4C",
    "gray": "#767676",
    "light": "#D9E2E8",
}

SCALE_LABELS = {
    "spot_1": "1 spot",
    "patch_7": "7 spots",
    "patch_19": "19 spots",
    "patch_37": "37 spots",
    "donor_spatial_pseudobulk": "Spatial\npseudobulk",
    "donor_bulk": "Bulk",
}
SCALE_ORDER = list(SCALE_LABELS)


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#222222",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "axes.labelcolor": "#222222",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def effect_panel(
    ax,
    effects: pd.DataFrame,
    analysis_set: str,
    endpoint: str,
    title: str,
    include_bulk: bool,
    show_adjusted: bool = True,
) -> None:
    scales = SCALE_ORDER[:5] + (["donor_bulk"] if include_bulk else [])
    x = np.arange(len(scales))
    series = [("unadjusted", COLORS["navy"], -0.08, "o")]
    if show_adjusted:
        series.append(("composition_adjusted", COLORS["orange"], 0.08, "s"))
    for score, color, offset, marker in series:
        sub = (
            effects.loc[
                effects["analysis_set"].eq(analysis_set)
                & effects["endpoint"].eq(endpoint)
                & effects["score"].eq(score)
            ]
            .set_index("scale")
            .reindex(scales)
        )
        available = sub["effect"].notna().to_numpy()
        if not available.any():
            continue
        xx = x[available] + offset
        yy = sub.loc[available, "effect"].to_numpy(float)
        low = sub.loc[available, "ci_low"].to_numpy(float)
        high = sub.loc[available, "ci_high"].to_numpy(float)
        ax.errorbar(
            xx,
            yy,
            yerr=np.vstack([yy - low, high - yy]),
            fmt=marker + "-",
            color=color,
            markersize=5.2,
            lw=1.6,
            capsize=2.5,
            label=(
                "Unadjusted"
                if score == "unadjusted"
                else "Composition-adjusted"
            ),
        )
    ax.axhline(0, color="#8A8A8A", lw=0.9, ls="--", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([SCALE_LABELS[scale] for scale in scales], fontsize=6.8)
    ax.set_ylabel("Effect in FISUS40 units")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
    if len(scales) > 1:
        ax.margins(x=0.05)


def correlation_heatmap(ax, scores: pd.DataFrame) -> None:
    scales = ["spot_1", "patch_37", "donor_spatial_pseudobulk", "donor_bulk"]
    wide = scores.pivot_table(index="donor", columns="scale", values="FISUS40")
    matrix = np.full((len(scales), len(scales)), np.nan)
    counts = np.zeros_like(matrix, dtype=int)
    for i, left in enumerate(scales):
        for j, right in enumerate(scales):
            if left not in wide or right not in wide:
                continue
            if left == right:
                valid = wide[[left]].dropna()
                counts[i, j] = len(valid)
                if len(valid) >= 4:
                    matrix[i, j] = 1.0
                continue
            valid = wide[[left, right]].dropna()
            counts[i, j] = len(valid)
            if len(valid) >= 4:
                matrix[i, j] = valid[left].corr(valid[right], method="spearman")
    image = ax.imshow(
        matrix,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        origin="lower",
    )
    for i in range(len(scales)):
        for j in range(len(scales)):
            if np.isfinite(matrix[i, j]):
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:.2f}\nn={counts[i, j]}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(matrix[i, j]) > 0.58 else "#222222",
                )
    labels = ["1 spot", "37 spots", "Spatial\npseudobulk", "Bulk"]
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.set_title(
        "Donor-score rank agreement across scales",
        loc="left",
        fontweight="bold",
        fontsize=11,
    )
    cbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman rho", fontsize=8)
    cbar.ax.tick_params(labelsize=7)


def bulk_scatter(ax, paired_scores: pd.DataFrame) -> None:
    wide = paired_scores.pivot_table(
        index=["donor"],
        columns="scale",
        values="FISUS40",
    ).reset_index()
    metadata = paired_scores[["donor", "stage", "lauren"]].drop_duplicates("donor")
    wide = wide.merge(metadata, on="donor", how="left")
    valid = wide[
        ["donor", "stage", "lauren", "donor_spatial_pseudobulk", "donor_bulk"]
    ].dropna()
    stage_colors = {
        "I": COLORS["teal"],
        "Stage I": COLORS["teal"],
        "II": COLORS["navy"],
        "Stage II": COLORS["navy"],
        "III": COLORS["red"],
        "Stage III": COLORS["red"],
    }
    for stage, frame in valid.groupby("stage"):
        ax.scatter(
            frame["donor_spatial_pseudobulk"],
            frame["donor_bulk"],
            s=38,
            color=stage_colors.get(stage, COLORS["gray"]),
            edgecolor="white",
            linewidth=0.5,
            label=str(stage).replace("Stage ", "Stage "),
            alpha=0.9,
        )
    pearson = valid["donor_spatial_pseudobulk"].corr(
        valid["donor_bulk"], method="pearson"
    )
    spearman = valid["donor_spatial_pseudobulk"].corr(
        valid["donor_bulk"], method="spearman"
    )
    ax.text(
        0.03,
        0.97,
        f"r={pearson:.2f}\nrho={spearman:.2f}\nn={len(valid)}",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
    )
    ax.axhline(0, color=COLORS["light"], lw=0.8, zorder=0)
    ax.axvline(0, color=COLORS["light"], lw=0.8, zorder=0)
    ax.set_xlabel("Spatial pseudobulk FISUS40")
    ax.set_ylabel("Matched bulk FISUS40")
    ax.set_title(
        "Matched spatial and bulk donor scores",
        loc="left",
        fontweight="bold",
        fontsize=11,
    )
    ax.legend(frameon=False, fontsize=7, title="Stage", title_fontsize=7)


def main() -> None:
    setup_style()
    effects = pd.read_csv(ANALYSIS / "clinical_scale_effects.tsv", sep="\t")
    scores = pd.read_csv(ANALYSIS / "donor_scale_scores.tsv", sep="\t")
    paired = pd.read_csv(ANALYSIS / "paired_donor_scale_scores.tsv", sep="\t")

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.1))
    effect_panel(
        axes[0, 0],
        effects,
        "all_spatial_donors",
        "lauren_diffuse_vs_intestinal",
        "A  Lauren: diffuse minus intestinal",
        include_bulk=False,
    )
    axes[0, 0].text(
        0.02,
        0.96,
        "n=13 donors (diffuse 6, intestinal 7)",
        transform=axes[0, 0].transAxes,
        va="top",
        fontsize=7.2,
        color=COLORS["gray"],
    )
    axes[0, 0].legend(frameon=False, fontsize=7, loc="best")

    effect_panel(
        axes[0, 1],
        effects,
        "paired_spatial_and_bulk",
        "lauren_diffuse_vs_intestinal",
        "B  Paired Lauren effect through bulk",
        include_bulk=True,
    )
    axes[0, 1].text(
        0.02,
        0.96,
        "n=8 paired donors (diffuse 2, intestinal 6)",
        transform=axes[0, 1].transAxes,
        va="top",
        fontsize=7.2,
        color=COLORS["gray"],
    )
    axes[0, 1].legend(frameon=False, fontsize=7, loc="best")

    correlation_heatmap(axes[0, 2], scores)

    effect_panel(
        axes[1, 0],
        effects,
        "all_spatial_donors",
        "stage_per_level",
        "C  Stage trend: per level",
        include_bulk=False,
    )
    axes[1, 0].text(
        0.02,
        0.96,
        "n=20 donors (I 2, II 6, III 12)",
        transform=axes[1, 0].transAxes,
        va="top",
        fontsize=7.2,
        color=COLORS["gray"],
    )
    axes[1, 0].legend(frameon=False, fontsize=7, loc="best")

    effect_panel(
        axes[1, 1],
        effects,
        "paired_spatial_and_bulk",
        "stage_per_level",
        "D  Paired stage effect through bulk",
        include_bulk=True,
    )
    axes[1, 1].text(
        0.02,
        0.96,
        "n=12 paired donors (I 1, II 4, III 7)",
        transform=axes[1, 1].transAxes,
        va="top",
        fontsize=7.2,
        color=COLORS["gray"],
    )
    axes[1, 1].legend(frameon=False, fontsize=7, loc="best")

    bulk_scatter(axes[1, 2], paired)

    for ax in axes.flat:
        ax.title.set_color("#111111")
        ax.grid(axis="y", color="#EEF1F3", lw=0.6)
        ax.set_axisbelow(True)

    fig.text(
        0.01,
        0.01,
        "Effects are raw FISUS40 differences; bars are 95% CIs. "
        "All analyses are donor-level and exploratory.",
        fontsize=7.3,
        color="#4D4D4D",
    )
    fig.tight_layout(rect=(0, 0.025, 1, 1), w_pad=2.0, h_pad=2.0)
    for suffix in ("png", "pdf"):
        path = FIGURES / f"Figure9_scale_clinical_v27.{suffix}"
        fig.savefig(path, dpi=350 if suffix == "png" else None, bbox_inches="tight")
    print(FIGURES / "Figure9_scale_clinical_v27.png")


if __name__ == "__main__":
    main()
