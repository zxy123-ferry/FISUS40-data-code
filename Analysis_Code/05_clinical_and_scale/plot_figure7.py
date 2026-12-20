from __future__ import annotations
import os

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(
    os.environ.get("FISUS40_WORKSPACE", Path.home() / "FISUS40_WORKSPACE")
)
ANALYSIS = ROOT / "work" / "fisus_v25" / "analysis"
FIGURES = ROOT / "work" / "fisus_v25" / "figures"

COLORS = {
    "navy": "#264653",
    "teal": "#2A9D8F",
    "orange": "#D97745",
    "blue": "#2F6F9F",
    "gold": "#C79A36",
    "grey": "#6F7782",
    "light_grey": "#D8DDE3",
    "pale_blue": "#E8F1F7",
    "pale_teal": "#E6F3F0",
    "pale_orange": "#F8ECE5",
}


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.6,
            "axes.labelsize": 9.3,
            "xtick.labelsize": 8.7,
            "ytick.labelsize": 8.7,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_title(axis, letter: str, text: str) -> None:
    axis.set_title(
        f"{letter}  {text}",
        loc="left",
        fontsize=9.8,
        fontweight="bold",
        pad=7,
    )


def clean(axis) -> None:
    axis.grid(axis="y", color="#E7EBEF", linewidth=0.65, zorder=0)
    axis.set_axisbelow(True)
    axis.tick_params(length=3, width=0.7, pad=2.5)


def build() -> None:
    configure()
    summary = pd.read_csv(ANALYSIS / "scale_control_summary.tsv", sep="\t")
    contrasts = pd.read_csv(ANALYSIS / "scale_contrasts.tsv", sep="\t")
    rank = pd.read_csv(ANALYSIS / "hallmark_scale_ranking.tsv", sep="\t")
    stability = pd.read_csv(ANALYSIS / "hallmark_rank_stability.tsv", sep="\t")

    fig, axes = plt.subplots(
        2, 2, figsize=(9.2, 8.9), layout="constrained"
    )
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    cohort_colors = {
        "GSE270678": COLORS["teal"],
        "GSE251950": COLORS["orange"],
    }
    x_map = {1: 0.0, 7: np.log2(7), 19: np.log2(19), 37: np.log2(37)}
    x_labels = ["1", "7", "19", "37"]
    for cohort in ["GSE270678", "GSE251950"]:
        color = cohort_colors[cohort]
        contiguous = summary.loc[
            summary["signature"].eq("FISUS40")
            & summary["mode"].eq("contiguous")
            & summary["cohort"].eq(cohort)
        ].sort_values("scale")
        random = summary.loc[
            summary["signature"].eq("FISUS40")
            & summary["mode"].eq("random_matched")
            & summary["cohort"].eq(cohort)
        ].sort_values("scale")
        x_contiguous = np.array([x_map[int(scale)] for scale in contiguous["scale"]])
        x_random = np.array([x_map[int(scale)] for scale in random["scale"]])
        ax_a.plot(
            x_contiguous,
            contiguous["mean"],
            marker="o",
            color=color,
            linewidth=1.8,
            label=f"{cohort.replace('GSE', '')} contiguous",
        )
        ax_a.fill_between(
            x_contiguous,
            contiguous["ci_low"],
            contiguous["ci_high"],
            color=color,
            alpha=0.15,
            linewidth=0,
        )
        ax_a.plot(
            x_random,
            random["mean"],
            marker="s",
            linestyle="--",
            color=color,
            linewidth=1.5,
            alpha=0.85,
            label=f"{cohort.replace('GSE', '')} count-matched",
        )
    ax_a.set_xticks([x_map[s] for s in [1, 7, 19, 37]], x_labels)
    ax_a.set_xlabel("Spots aggregated per patch")
    ax_a.set_ylabel("Δjoint FISUS40")
    ax_a.axhline(0, color="#8A929A", linewidth=0.7)
    clean(ax_a)
    panel_title(ax_a, "A", "Scale curves")
    ax_a.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.0, -0.19),
        ncol=2,
        fontsize=6.7,
        handlelength=2.4,
        columnspacing=1.1,
    )

    raw = contrasts.loc[
        contrasts["comparison"].str.startswith("contiguous_minus_random")
        & contrasts["signature"].eq("FISUS40")
    ].copy()
    adjusted = contrasts.loc[
        contrasts["comparison"].str.startswith("contiguous_minus_random")
        & contrasts["signature"].eq("FISUS40_composition_adjusted")
    ].copy()
    labels = []
    y_values = []
    estimates = []
    lows = []
    highs = []
    colors = []
    y = 0
    for cohort in ["GSE270678", "GSE251950"]:
        for scale in [7, 19, 37]:
            for frame, suffix, alpha in ((raw, "raw", 0.95), (adjusted, "adjusted", 0.55)):
                row = frame.loc[
                    frame["cohort"].eq(cohort) & frame["scale"].eq(scale)
                ]
                if row.empty:
                    continue
                row = row.iloc[0]
                labels.append(f"{cohort.replace('GSE', '')} · {scale} · {suffix}")
                y_values.append(y)
                estimates.append(float(row["effect"]))
                lows.append(float(row["ci_low"]))
                highs.append(float(row["ci_high"]))
                colors.append(cohort_colors[cohort])
                y += 1
        y += 0.4
    ax_b.axvline(0, color="#8A929A", linewidth=0.8)
    for yi, est, low, high, color in zip(y_values, estimates, lows, highs, colors):
        ax_b.plot([low, high], [yi, yi], color=color, linewidth=1.4, alpha=0.9)
        ax_b.scatter([est], [yi], color=color, s=20, zorder=3)
    ax_b.set_yticks(y_values, labels)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Contiguous minus random Δjoint")
    clean(ax_b)
    ax_b.grid(axis="x", color="#E7EBEF", linewidth=0.65)
    ax_b.grid(axis="y", visible=False)
    panel_title(ax_b, "B", "Adjacency and composition")

    local = contrasts.loc[contrasts["comparison"].eq("local_minus_37")].copy()
    main_signatures = [
        "FISUS40",
        "FISUS40_composition_adjusted",
        "Protein Secretion",
        "UPR",
        "Ouyang7",
        "NOX5-14",
        "Glycolysis",
    ]
    label_map = {
        "FISUS40": "FISUS40",
        "FISUS40_composition_adjusted": "FISUS40, adjusted",
        "Protein Secretion": "Protein Secretion",
        "UPR": "UPR",
        "Ouyang7": "Ouyang7",
        "NOX5-14": "NOX5-14",
        "Glycolysis": "Glycolysis",
    }
    y = 0
    y_ticks = []
    y_labels = []
    for cohort in ["GSE270678", "GSE251950"]:
        color = cohort_colors[cohort]
        for signature in main_signatures:
            row = local.loc[
                local["cohort"].eq(cohort) & local["signature"].eq(signature)
            ]
            if row.empty:
                continue
            row = row.iloc[0]
            ax_c.plot(
                [float(row["ci_low"]), float(row["ci_high"])],
                [y, y],
                color=color,
                linewidth=1.3,
            )
            ax_c.scatter([float(row["effect"])], [y], color=color, s=18, zorder=3)
            y_ticks.append(y)
            y_labels.append(f"{cohort.replace('GSE', '')} · {label_map[signature]}")
            y += 1
        random_rows = local.loc[
            local["cohort"].eq(cohort) & local["signature"].str.startswith("Random40_")
        ]
        if not random_rows.empty:
            values = random_rows["effect"].to_numpy(float)
            ax_c.axhspan(
                y - 0.4,
                y,
                xmin=0,
                xmax=0,
                alpha=0,
            )
            ax_c.scatter(
                values,
                np.full(len(values), y),
                color=COLORS["light_grey"],
                edgecolor=COLORS["grey"],
                s=11,
                alpha=0.55,
                zorder=1,
            )
            y_ticks.append(y)
            y_labels.append(f"{cohort.replace('GSE', '')} · 20 random 40-gene sets")
            y += 1.4
    ax_c.axvline(0, color="#8A929A", linewidth=0.8)
    ax_c.set_yticks(y_ticks, y_labels)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Δjoint at 1 spot minus 37 spots")
    clean(ax_c)
    ax_c.grid(axis="x", color="#E7EBEF", linewidth=0.65)
    ax_c.grid(axis="y", visible=False)
    panel_title(ax_c, "C", "Scale difference by signature")

    left = rank.loc[rank["scale"].eq(1)].set_index("hallmark")["mean_rho"]
    right = rank.loc[rank["scale"].eq(37)].set_index("hallmark")["mean_rho"]
    common = left.index.intersection(right.index)
    left = left.loc[common]
    right = right.loc[common]
    ax_d.scatter(
        left,
        right,
        s=18,
        color=COLORS["blue"],
        alpha=0.72,
        edgecolor="white",
        linewidth=0.4,
    )
    low = min(float(left.min()), float(right.min())) - 0.01
    high = max(float(left.max()), float(right.max())) + 0.01
    ax_d.plot([low, high], [low, high], color="#9AA1A8", linestyle="--", linewidth=0.8)
    top_labels = set(left.nlargest(5).index) | set(right.nlargest(5).index)
    offsets = {
        "Glycolysis": (4, -7),
        "E2F Targets": (4, 5),
        "G2-M Checkpoint": (4, -10),
        "Hypoxia": (4, 5),
        "mTORC1 Signaling": (-78, 4),
        "Unfolded Protein Response": (-72, -11),
        "Protein Secretion": (4, -10),
    }
    for name in top_labels:
        if name in left.index:
            ax_d.annotate(
                name,
                (float(left.loc[name]), float(right.loc[name])),
                xytext=offsets.get(name, (4, 4)),
                textcoords="offset points",
                fontsize=7.3,
                color=COLORS["navy"],
            )
    row = stability.loc[
        stability["reference_scale"].eq(1)
        & stability["comparison_scale"].eq(37)
    ].iloc[0]
    ax_d.text(
        0.02,
        0.97,
        f"Spearman rho={float(row['spearman_rho']):.3f}\n"
        f"Top-5 overlap={int(row['top5_overlap'])}/5\n"
        f"Sign changes={int(row['sign_changes'])}",
        transform=ax_d.transAxes,
        va="top",
        fontsize=8.2,
        color=COLORS["navy"],
    )
    ax_d.set_xlim(low, high)
    ax_d.set_ylim(low, high)
    ax_d.set_xlabel("Residual-K association at 1 spot")
    ax_d.set_ylabel("Residual-K association at 37 spots")
    clean(ax_d)
    ax_d.grid(axis="x", color="#E7EBEF", linewidth=0.65)
    panel_title(ax_d, "D", "Hallmark rank stability")

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIGURES / "Figure7_v25_scale_validation.png",
        dpi=450,
        bbox_inches="tight",
        pad_inches=0.08,
    )
    fig.savefig(
        FIGURES / "Figure7_v25_scale_validation.pdf",
        bbox_inches="tight",
        pad_inches=0.08,
    )
    plt.close(fig)
    print(FIGURES / "Figure7_v25_scale_validation.png")


if __name__ == "__main__":
    build()
