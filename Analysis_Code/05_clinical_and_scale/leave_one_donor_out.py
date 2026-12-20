from __future__ import annotations
import os

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(
    os.environ.get("FISUS40_WORKSPACE", Path.home() / "FISUS40_WORKSPACE")
)
ANALYSIS = ROOT / "work" / "fisus_v27_clinical_scale" / "analysis"


def endpoint_frame(frame: pd.DataFrame, endpoint: str) -> pd.DataFrame:
    frame = frame.copy()
    if endpoint == "lauren_diffuse_vs_intestinal":
        return frame.loc[frame["lauren"].isin(["Diffuse", "Intestinal"])].copy()
    if endpoint == "stage_per_level":
        return frame
    if endpoint == "stage_iii_vs_ii":
        return frame.loc[frame["stage_num"].isin([2, 3])].copy()
    raise ValueError(endpoint)


def effect(frame: pd.DataFrame, endpoint: str) -> float:
    if endpoint == "lauren_diffuse_vs_intestinal":
        return float(
            frame.loc[frame["lauren"].eq("Diffuse"), "FISUS40"].mean()
            - frame.loc[frame["lauren"].eq("Intestinal"), "FISUS40"].mean()
        )
    if endpoint == "stage_per_level":
        valid = frame[["stage_num", "FISUS40"]].dropna()
        if valid["stage_num"].nunique() < 2:
            return np.nan
        return float(
            np.polyfit(
                valid["stage_num"].to_numpy(float),
                valid["FISUS40"].to_numpy(float),
                1,
            )[0]
        )
    if endpoint == "stage_iii_vs_ii":
        return float(
            frame.loc[frame["stage_num"].eq(3), "FISUS40"].mean()
            - frame.loc[frame["stage_num"].eq(2), "FISUS40"].mean()
        )
    raise ValueError(endpoint)


def main() -> None:
    all_scores = pd.read_csv(ANALYSIS / "donor_scale_scores.tsv", sep="\t")
    paired = pd.read_csv(ANALYSIS / "paired_donor_scale_scores.tsv", sep="\t")
    rows = []
    for analysis_set, frame in (
        (
            "all_spatial_donors",
            all_scores.loc[all_scores["scale"].ne("donor_bulk")].copy(),
        ),
        ("paired_spatial_and_bulk", paired),
    ):
        for endpoint in (
            "lauren_diffuse_vs_intestinal",
            "stage_per_level",
            "stage_iii_vs_ii",
        ):
            endpoint_data = endpoint_frame(frame, endpoint)
            for scale, scale_frame in endpoint_data.groupby("scale"):
                base = effect(scale_frame, endpoint)
                donor_effects = []
                for donor in scale_frame["donor"].unique():
                    reduced = scale_frame.loc[scale_frame["donor"].ne(donor)]
                    if endpoint == "lauren_diffuse_vs_intestinal":
                        if not {
                            "Diffuse",
                            "Intestinal",
                        }.issubset(set(reduced["lauren"])):
                            continue
                    if endpoint in {"stage_per_level", "stage_iii_vs_ii"}:
                        if reduced["stage_num"].nunique() < 2:
                            continue
                    donor_effects.append(effect(reduced, endpoint))
                donor_effects = np.asarray(donor_effects, dtype=float)
                donor_effects = donor_effects[np.isfinite(donor_effects)]
                rows.append(
                    {
                        "analysis_set": analysis_set,
                        "endpoint": endpoint,
                        "scale": scale,
                        "n_donors": scale_frame["donor"].nunique(),
                        "base_effect": base,
                        "loo_min": donor_effects.min(),
                        "loo_max": donor_effects.max(),
                        "max_abs_change": np.max(np.abs(donor_effects - base)),
                        "sign_changes": int(
                            np.sum(np.sign(donor_effects) != np.sign(base))
                        ),
                        "n_valid_loo": len(donor_effects),
                    }
                )
    result = pd.DataFrame(rows)
    result.to_csv(ANALYSIS / "leave_one_donor_out.tsv", sep="\t", index=False)
    print(ANALYSIS / "leave_one_donor_out.tsv")


if __name__ == "__main__":
    main()
