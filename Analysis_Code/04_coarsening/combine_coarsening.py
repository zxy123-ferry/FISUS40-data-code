from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent / "analysis"
BOOTSTRAP_DRAWS = 20000
SEED = 2026112602


def stratified_bootstrap(
    differences: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    point = float(np.mean([values.mean() for values in differences.values()]))
    draws = np.zeros(BOOTSTRAP_DRAWS)
    for values in differences.values():
        sampled = rng.choice(
            values,
            size=(BOOTSTRAP_DRAWS, len(values)),
            replace=True,
        ).mean(axis=1)
        draws += sampled / len(differences)
    return point, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def main() -> None:
    donors = pd.read_csv(OUT / "coarsening_donor_effects.tsv", sep="\t")
    rng = np.random.default_rng(SEED)
    rows = []
    for scale in [7, 19, 37]:
        diff_by_cohort = {}
        diff_adj_by_cohort = {}
        for cohort in ["GSE270678", "GSE251950"]:
            local = donors.loc[
                donors["cohort"].eq(cohort) & donors["scale"].eq(1)
            ].set_index("donor")
            coarse = donors.loc[
                donors["cohort"].eq(cohort) & donors["scale"].eq(scale)
            ].set_index("donor")
            common = local.index.intersection(coarse.index)
            diff_by_cohort[cohort] = (
                local.loc[common, "delta_joint"]
                - coarse.loc[common, "delta_joint"]
            ).to_numpy(float)
            diff_adj_by_cohort[cohort] = (
                local.loc[common, "delta_joint_composition_adjusted"]
                - coarse.loc[common, "delta_joint_composition_adjusted"]
            ).to_numpy(float)
        raw = stratified_bootstrap(diff_by_cohort, rng)
        adjusted = stratified_bootstrap(diff_adj_by_cohort, rng)
        rows.append(
            {
                "comparison": f"local_minus_{scale}",
                "cohorts": "+".join(diff_by_cohort),
                "n_donors": sum(len(values) for values in diff_by_cohort.values()),
                "delta_scale_stratified_mean": raw[0],
                "delta_scale_stratified_ci_low": raw[1],
                "delta_scale_stratified_ci_high": raw[2],
                "delta_scale_positive_donors": int(
                    sum((values > 0).sum() for values in diff_by_cohort.values())
                ),
                "adjusted_stratified_mean": adjusted[0],
                "adjusted_stratified_ci_low": adjusted[1],
                "adjusted_stratified_ci_high": adjusted[2],
                "adjusted_positive_donors": int(
                    sum((values > 0).sum() for values in diff_adj_by_cohort.values())
                ),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "coarsening_combined_scale_tests.tsv", sep="\t", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
