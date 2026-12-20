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
ANALYSIS = ROOT / "work" / "fisus_v25" / "analysis" / "clinical"
FIGURES = ROOT / "work" / "fisus_v25" / "figures"

COLORS = {
    "teal": "#2A9D8F",
    "orange": "#D97745",
    "blue": "#2F6F9F",
    "gold": "#C79A36",
    "grey": "#6F7782",
    "navy": "#264653",
    "light": "#D8DDE3",
}


def setup() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.3,
            "axes.labelsize": 9.2,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel(axis, letter: str, title: str) -> None:
    axis.set_title(
        f"{letter}  {title}",
        loc="left",
        pad=7,
        fontsize=10.2,
        fontweight="bold",
    )


def clean(axis) -> None:
    axis.grid(axis="y", color="#E7EBEF", linewidth=0.65)
    axis.set_axisbelow(True)
    axis.tick_params(length=3, width=0.7, pad=2.5)


def add_jitter(axis, x, y, color, rng):
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    axis.scatter(
        x_values + rng.normal(0, 0.055, len(x_values)),
        y_values,
        s=14,
        color=color,
        alpha=0.52,
        edgecolor="white",
        linewidth=0.3,
        zorder=2,
    )


def build() -> None:
    setup()
    tcga = pd.read_csv(ANALYSIS / "TCGA_STAD_clinical_analysis_dataset.tsv", sep="\t")
    gse = pd.read_csv(ANALYSIS / "GSE84437_clinical_analysis_dataset.tsv", sep="\t")
    cox = pd.read_csv(ANALYSIS / "FISUS40_clinical_cox_models.tsv", sep="\t")
    assoc = pd.read_csv(ANALYSIS / "FISUS40_clinical_associations.tsv", sep="\t")

    fig, axes = plt.subplots(
        2, 2, figsize=(9.3, 8.4), layout="constrained"
    )
    ax_a, ax_b, ax_c, ax_d = axes.ravel()
    rng = np.random.default_rng(20261201)

    adjusted = cox.loc[cox["model"].eq("adjusted")].copy()
    x = np.arange(len(adjusted))
    ax_a.axvline(1.0, color="#8A929A", linewidth=0.8)
    for index, (_, row) in enumerate(adjusted.iterrows()):
        color = COLORS["teal"] if row["cohort"] == "GSE270678" else COLORS["orange"]
        color = COLORS["teal"] if row["cohort"] == "GSE84437" else COLORS["blue"]
        ax_a.plot(
            [row["exp(coef) lower 95%"], row["exp(coef) upper 95%"]],
            [index, index],
            color=color,
            linewidth=1.5,
        )
        ax_a.scatter([row["exp(coef)"]], [index], s=30, color=color, zorder=3)
        ax_a.text(
            row["exp(coef) upper 95%"] + 0.035,
            index,
            f"HR {row['exp(coef)']:.2f}; p={row['p']:.2f}",
            va="center",
            fontsize=7.8,
            color=COLORS["navy"],
        )
    ax_a.set_yticks(
        x,
        [
            f"{row.cohort}\n(n={int(row.n)}, events={int(row.events)})"
            for row in adjusted.itertuples()
        ],
    )
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.45, 1.45)
    ax_a.set_xlabel("Adjusted overall-survival hazard ratio per SD")
    panel(ax_a, "A", "FISUS40 and overall survival")

    lauren_order = ["Intestinal", "Diffuse", "Mixed", "Other/NOS"]
    lauren_colors = {
        "Intestinal": COLORS["teal"],
        "Diffuse": COLORS["orange"],
        "Mixed": COLORS["gold"],
        "Other/NOS": COLORS["grey"],
    }
    positions = np.arange(len(lauren_order))
    box_data = []
    for category in lauren_order:
        values = tcga.loc[tcga["Lauren"].eq(category), "FISUS40_z"].dropna().to_numpy()
        box_data.append(values)
        if len(values):
            add_jitter(ax_b, np.full(len(values), positions[lauren_order.index(category)]), values, lauren_colors[category], rng)
    ax_b.boxplot(
        box_data,
        positions=positions,
        widths=0.55,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "white", "edgecolor": COLORS["navy"], "linewidth": 0.8},
        medianprops={"color": COLORS["navy"], "linewidth": 1.1},
        whiskerprops={"color": COLORS["navy"], "linewidth": 0.7},
        capprops={"color": COLORS["navy"], "linewidth": 0.7},
    )
    ax_b.set_xticks(positions, [f"{name}\n(n={len(values)})" for name, values in zip(lauren_order, box_data)])
    ax_b.axhline(0, color="#8A929A", linewidth=0.7)
    ax_b.set_ylabel("FISUS40, SD units")
    clean(ax_b)
    panel(ax_b, "B", "Lauren class")
    diffuse = assoc.loc[
        assoc["endpoint"].eq("Lauren class (diffuse vs intestinal)")
    ].iloc[0]
    ax_b.text(
        0.02,
        0.98,
        f"Diffuse vs intestinal: {diffuse['estimate']:.2f} SD\nFDR={diffuse['FDR']:.3g}",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=7.6,
        color=COLORS["navy"],
    )

    subtype_order = ["CIN", "GS", "MSI", "EBV", "Unclassified"]
    subtype_data = tcga["molecular_subtype"].fillna("Unclassified")
    subtype_colors = {
        "CIN": COLORS["blue"],
        "GS": COLORS["orange"],
        "MSI": COLORS["teal"],
        "EBV": COLORS["gold"],
        "Unclassified": COLORS["grey"],
    }
    positions = np.arange(len(subtype_order))
    box_data = []
    for category in subtype_order:
        values = tcga.loc[subtype_data.eq(category), "FISUS40_z"].dropna().to_numpy()
        box_data.append(values)
        if len(values):
            add_jitter(ax_c, np.full(len(values), positions[subtype_order.index(category)]), values, subtype_colors[category], rng)
    ax_c.boxplot(
        box_data,
        positions=positions,
        widths=0.55,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "white", "edgecolor": COLORS["navy"], "linewidth": 0.8},
        medianprops={"color": COLORS["navy"], "linewidth": 1.1},
        whiskerprops={"color": COLORS["navy"], "linewidth": 0.7},
        capprops={"color": COLORS["navy"], "linewidth": 0.7},
    )
    ax_c.set_xticks(positions, [f"{name}\n(n={len(values)})" for name, values in zip(subtype_order, box_data)])
    ax_c.axhline(0, color="#8A929A", linewidth=0.7)
    ax_c.set_ylabel("FISUS40, SD units")
    clean(ax_c)
    panel(ax_c, "C", "TCGA molecular subtype")

    response = tcga.loc[
        tcga["treatment_response"].notna(),
        ["FISUS40_z", "treatment_response"],
    ].copy()
    response["quartile"] = pd.qcut(
        response["FISUS40_z"],
        q=4,
        labels=["Q1", "Q2", "Q3", "Q4"],
    )
    response_summary = (
        response.groupby("quartile", observed=True)
        .agg(
            response_rate=("treatment_response", "mean"),
            responders=("treatment_response", "sum"),
            n=("treatment_response", "size"),
        )
        .reset_index()
    )
    bar_colors = ["#E9C46A", "#E3A857", "#D97745", "#A94F36"]
    x_positions = np.arange(len(response_summary))
    response_pct = response_summary["response_rate"].to_numpy() * 100
    ax_d.bar(
        x_positions,
        response_pct,
        color=bar_colors,
        width=0.68,
        edgecolor="white",
        linewidth=0.8,
    )
    for x, row in zip(x_positions, response_summary.itertuples()):
        ax_d.text(
            x,
            row.response_rate * 100 + 2,
            f"{int(row.responders)}/{int(row.n)}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=COLORS["navy"],
        )
    response_row = assoc.loc[
        assoc["endpoint"].str.startswith("First-course treatment outcome")
    ].iloc[0]
    ax_d.text(
        0.02,
        0.98,
        f"Adjusted OR per SD={np.exp(response_row['estimate']):.2f} "
        f"({np.exp(response_row['ci_low']):.2f}-{np.exp(response_row['ci_high']):.2f})\n"
        f"p={response_row['p_value']:.3g}; not regimen-specific",
        transform=ax_d.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
        color=COLORS["navy"],
    )
    ax_d.set_xticks(x_positions, response_summary["quartile"].astype(str))
    ax_d.set_ylim(0, 105)
    ax_d.set_ylabel("Complete/partial response (%)")
    clean(ax_d)
    panel(ax_d, "D", "First-course treatment outcome")

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIGURES / "Figure8_v25_clinical_anchor.png",
        dpi=450,
        bbox_inches="tight",
        pad_inches=0.08,
    )
    fig.savefig(
        FIGURES / "Figure8_v25_clinical_anchor.pdf",
        bbox_inches="tight",
        pad_inches=0.08,
    )
    plt.close(fig)
    print(FIGURES / "Figure8_v25_clinical_anchor.png")


if __name__ == "__main__":
    build()
