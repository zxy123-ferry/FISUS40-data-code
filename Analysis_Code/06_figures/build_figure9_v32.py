from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


CODE_ROOT = Path(__file__).resolve().parents[2]
DATA = Path(
    os.environ.get("FISUS40_CLINICAL_DATA", CODE_ROOT / "Source_Data" / "Clinical")
)
FIGURES = Path(
    os.environ.get(
        "FISUS40_FIGURE_DIR", CODE_ROOT.parents[1] / "Figures"
    )
)
SOURCE_SCRIPT = (
    CODE_ROOT
    / "Analysis_Code"
    / "05_clinical_and_scale"
    / "plot_scale_clinical.py"
)


def load_plot_module():
    spec = importlib.util.spec_from_file_location("scale_clinical_source", SOURCE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {SOURCE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ANALYSIS = DATA
    module.FIGURES = FIGURES
    return module


def main() -> None:
    plot = load_plot_module()
    plot.setup_style()

    effects = plot.pd.read_csv(DATA / "clinical_scale_effects.tsv", sep="\t")
    scores = plot.pd.read_csv(DATA / "donor_scale_scores.tsv", sep="\t")
    paired = plot.pd.read_csv(DATA / "paired_donor_scale_scores.tsv", sep="\t")

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.35))

    plot.effect_panel(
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
        color=plot.COLORS["gray"],
    )
    axes[0, 0].legend(frameon=False, fontsize=7, loc="best")

    plot.effect_panel(
        axes[0, 1],
        effects,
        "paired_spatial_and_bulk",
        "lauren_diffuse_vs_intestinal",
        "B  Paired Lauren effect through bulk",
        include_bulk=True,
    )
    axes[0, 1].legend(frameon=False, fontsize=7, loc="best")

    plot.correlation_heatmap(axes[0, 2], scores)
    axes[0, 2].set_title(
        "E  Donor-score rank agreement across scales",
        loc="left",
        fontweight="bold",
        fontsize=11,
    )

    plot.effect_panel(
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
        color=plot.COLORS["gray"],
    )
    axes[1, 0].legend(frameon=False, fontsize=7, loc="best")

    plot.effect_panel(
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
        color=plot.COLORS["gray"],
    )
    axes[1, 1].legend(frameon=False, fontsize=7, loc="best")

    plot.bulk_scatter(axes[1, 2], paired)
    axes[1, 2].set_title(
        "F  Matched spatial and bulk donor scores",
        loc="left",
        fontweight="bold",
        fontsize=11,
    )

    for axis in axes.flat:
        axis.title.set_color("#111111")
        axis.grid(axis="y", color="#EEF1F3", lw=0.6)
        axis.set_axisbelow(True)

    fig.suptitle(
        "Clinical associations across spatial and bulk scales",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.01,
        0.01,
        "Effects are raw FISUS40 differences; bars are 95% CIs. "
        "All analyses are donor-level and exploratory.",
        fontsize=7.3,
        color="#4D4D4D",
    )
    fig.tight_layout(rect=(0, 0.025, 1, 0.955), w_pad=2.0, h_pad=2.0)

    FIGURES.mkdir(parents=True, exist_ok=True)
    png_path = FIGURES / "Figure9.png"
    pdf_path = FIGURES / "Figure9.pdf"
    tif_path = FIGURES / "Figure9.tif"
    fig.savefig(png_path, dpi=350, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    Image.open(png_path).convert("RGB").save(
        tif_path,
        format="TIFF",
        compression="tiff_lzw",
        dpi=(350, 350),
    )
    print(png_path)
    print(pdf_path)
    print(tif_path)


if __name__ == "__main__":
    main()
