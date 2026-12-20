from __future__ import annotations
import os

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/revision_v17_novelty_20261125"))
V17 = ROOT / "package_taxonomy_v4_20261126_final"
V18 = ROOT / "v18_stats_bridge_20261126"
OUT = V18 / "analysis"
SPOTS = V17 / "analysis" / "four_state_spatial_spot_assignments.tsv.gz"

FEATURES = [
    "tumor_core",
    "Epi",
    "macrophage",
    "CAF",
    "myeloid",
    "plasma",
    "chief",
    "TLS",
    "stromal_interface",
]


def neighbor_means(frame: pd.DataFrame) -> pd.DataFrame:
    coordinates = frame[["array_row", "array_col"]].to_numpy(float)
    _, indices = cKDTree(coordinates).query(
        coordinates, k=min(7, len(coordinates))
    )
    if indices.ndim == 1:
        indices = indices[:, None]
    neighbors = indices[:, 1:]
    output = frame[["barcode", "cohort", "section", "donor"]].copy()
    for feature in FEATURES:
        output[f"neighbor_{feature}"] = frame[feature].to_numpy(float)[
            neighbors
        ].mean(axis=1)
    return output


def choose_k(train: np.ndarray, rng: np.random.Generator) -> tuple[int, pd.DataFrame]:
    sample_size = min(20000, len(train))
    sample_index = rng.choice(len(train), size=sample_size, replace=False)
    rows = []
    for k in [2, 3, 4, 5, 6]:
        model = KMeans(
            n_clusters=k,
            random_state=20261126,
            n_init=30,
            max_iter=500,
        ).fit(train)
        labels = model.labels_[sample_index]
        score = silhouette_score(
            train[sample_index],
            labels,
            sample_size=min(5000, sample_size),
            random_state=20261126,
        )
        rows.append(
            {
                "k": k,
                "silhouette": float(score),
                "inertia": float(model.inertia_),
            }
        )
    metrics = pd.DataFrame(rows)
    selected = int(metrics.sort_values("silhouette", ascending=False).iloc[0]["k"])
    return selected, metrics


def annotate_clusters(
    spots: pd.DataFrame,
    k: int,
) -> pd.DataFrame:
    rows = []
    for cluster, frame in spots.groupby("archetype"):
        row = {
            "archetype": int(cluster),
            "n_spots": len(frame),
            "n_donors": frame["donor"].nunique(),
            "fraction_G+C+": float(frame["four_state"].eq("G+C+").mean()),
            "fraction_FISUS_high_G+C+": float(
                frame["FISUS_high_G+C+"].fillna(False).mean()
            ),
        }
        for feature in FEATURES:
            row[f"centroid_z_{feature}"] = float(
                frame[f"neighbor_{feature}"].mean()
            )
        rows.append(row)
    annotation = pd.DataFrame(rows)
    feature_columns = [f"centroid_z_{feature}" for feature in FEATURES]
    annotation["dominant_features"] = annotation[feature_columns].apply(
        lambda row: ", ".join(
            column.removeprefix("centroid_z_")
            for column in row.sort_values(ascending=False).head(3).index
        ),
        axis=1,
    )
    return annotation


def enrichment_tests(
    spots: pd.DataFrame,
    cohort: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    donor_rows = []
    gcplus = spots.loc[spots["four_state"].eq("G+C+")].copy()
    total_high = int(gcplus["FISUS_high_G+C+"].fillna(False).sum())
    total_low = int(gcplus["FISUS_low_G+C+"].fillna(False).sum())
    for cluster, frame in gcplus.groupby("archetype"):
        high = int(frame["FISUS_high_G+C+"].fillna(False).sum())
        low = int(frame["FISUS_low_G+C+"].fillna(False).sum())
        other = int(len(frame) - high - low)
        rows.append(
            {
                "cohort": cohort,
                "archetype": int(cluster),
                "n_G+C+_spots": len(frame),
                "n_FISUS_high": high,
                "n_FISUS_low": low,
                "n_intermediate": other,
                "fraction_of_all_FISUS_high": high / total_high
                if total_high
                else np.nan,
                "fraction_of_all_FISUS_low": low / total_low
                if total_low
                else np.nan,
                "high_to_low_odds_ratio": (
                    ((high + 0.5) / (other + 1))
                    / ((low + 0.5) / (other + 1))
                ),
            }
        )
        for donor, donor_frame in frame.groupby("donor"):
            donor_rows.append(
                {
                    "cohort": cohort,
                    "archetype": int(cluster),
                    "donor": donor,
                    "n_G+C+_spots": len(donor_frame),
                    "n_FISUS_high": int(
                        donor_frame["FISUS_high_G+C+"].fillna(False).sum()
                    ),
                    "n_FISUS_low": int(
                        donor_frame["FISUS_low_G+C+"].fillna(False).sum()
                    ),
                }
            )
    enrichment = pd.DataFrame(rows)
    donor_counts = pd.DataFrame(donor_rows)
    donor_counts["fraction_high_in_archetype"] = np.where(
        donor_counts["n_FISUS_high"].gt(0),
        donor_counts["n_FISUS_high"]
        / donor_counts.groupby(["cohort", "donor"])["n_FISUS_high"].transform(
            "sum"
        ),
        np.nan,
    )
    donor_counts["fraction_low_in_archetype"] = np.where(
        donor_counts["n_FISUS_low"].gt(0),
        donor_counts["n_FISUS_low"]
        / donor_counts.groupby(["cohort", "donor"])["n_FISUS_low"].transform(
            "sum"
        ),
        np.nan,
    )
    return enrichment, donor_counts


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spots = pd.read_csv(SPOTS, sep="\t")
    neighbors = pd.concat(
        [
            neighbor_means(frame)
            for _, frame in spots.groupby("section", sort=False)
        ],
        ignore_index=True,
    )
    spots = spots.merge(
        neighbors,
        on=["barcode", "cohort", "section", "donor"],
        how="left",
        validate="one_to_one",
    )

    spots["FISUS_high_G+C+"] = False
    spots["FISUS_low_G+C+"] = False
    for _, index in spots.groupby("section").groups.items():
        section = spots.loc[index]
        gcplus = section.loc[section["four_state"].eq("G+C+")]
        if len(gcplus) < 40:
            continue
        high_cutoff = gcplus["FISUS40"].quantile(0.75)
        low_cutoff = gcplus["FISUS40"].quantile(0.25)
        spots.loc[
            gcplus.loc[gcplus["FISUS40"].ge(high_cutoff)].index,
            "FISUS_high_G+C+",
        ] = True
        spots.loc[
            gcplus.loc[gcplus["FISUS40"].le(low_cutoff)].index,
            "FISUS_low_G+C+",
        ] = True

    train = spots.loc[spots["cohort"].eq("GSE270678")].copy()
    train = train.dropna(subset=[f"neighbor_{feature}" for feature in FEATURES])
    selected_k, k_metrics = choose_k(
        train[[f"neighbor_{feature}" for feature in FEATURES]].to_numpy(float),
        np.random.default_rng(20261126),
    )
    scaler = StandardScaler().fit(
        train[[f"neighbor_{feature}" for feature in FEATURES]]
    )
    model = KMeans(
        n_clusters=selected_k,
        random_state=20261126,
        n_init=50,
        max_iter=800,
    ).fit(
        scaler.transform(
            train[[f"neighbor_{feature}" for feature in FEATURES]]
        )
    )
    valid = spots.dropna(
        subset=[f"neighbor_{feature}" for feature in FEATURES]
    ).copy()
    valid["archetype"] = model.predict(
        scaler.transform(
            valid[[f"neighbor_{feature}" for feature in FEATURES]]
        )
    )
    # Store centroids on the standardized scale for interpretation.
    centroids = pd.DataFrame(
        model.cluster_centers_, columns=FEATURES
    ).reset_index(names="archetype")

    annotation = annotate_clusters(valid, selected_k)
    annotation.to_csv(
        OUT / "v18_niche_archetype_annotation.tsv",
        sep="\t",
        index=False,
    )
    centroids.to_csv(
        OUT / "v18_niche_archetype_centroids.tsv",
        sep="\t",
        index=False,
    )
    k_metrics.to_csv(
        OUT / "v18_niche_archetype_k_selection.tsv",
        sep="\t",
        index=False,
    )

    enrichments = []
    donors = []
    for cohort, frame in valid.groupby("cohort"):
        enrichment, donor_counts = enrichment_tests(frame, cohort)
        enrichments.append(enrichment)
        donors.append(donor_counts)
    enrichment = pd.concat(enrichments, ignore_index=True)
    donors = pd.concat(donors, ignore_index=True)
    enrichment.to_csv(
        OUT / "v18_niche_archetype_enrichment.tsv",
        sep="\t",
        index=False,
    )
    donors.to_csv(
        OUT / "v18_niche_archetype_donor_counts.tsv",
        sep="\t",
        index=False,
    )

    donor_tests = []
    for cohort in ["GSE270678", "GSE251950"]:
        cohort_enrichment = enrichment.loc[enrichment["cohort"].eq(cohort)]
        top = cohort_enrichment.sort_values(
            "fraction_of_all_FISUS_high", ascending=False
        ).iloc[0]
        top_archetype = int(top["archetype"])
        cohort_donors = donors.loc[
            donors["cohort"].eq(cohort)
            & donors["archetype"].eq(top_archetype)
        ].copy()
        cohort_donors = cohort_donors.loc[
            cohort_donors["n_FISUS_high"].ge(3)
            & cohort_donors["n_FISUS_low"].ge(3)
        ]
        difference = (
            cohort_donors["fraction_high_in_archetype"]
            - cohort_donors["fraction_low_in_archetype"]
        ).dropna()
        donor_tests.append(
            {
                "cohort": cohort,
                "top_archetype": top_archetype,
                "n_donors": len(difference),
                "mean_fraction_difference": float(difference.mean()),
                "median_fraction_difference": float(difference.median()),
                "positive_donors": int((difference > 0).sum()),
                "wilcoxon_p": float(
                    wilcoxon(difference, alternative="two-sided").pvalue
                )
                if len(difference) >= 3 and np.any(difference != 0)
                else np.nan,
            }
        )
    donor_tests = pd.DataFrame(donor_tests)
    donor_tests.to_csv(
        OUT / "v18_niche_archetype_donor_tests.tsv",
        sep="\t",
        index=False,
    )

    valid.to_csv(
        OUT / "v18_niche_archetype_spot_assignments.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    summary = {
        "features": FEATURES,
        "training_cohort": "GSE270678",
        "test_cohort": "GSE251950",
        "selected_k": selected_k,
        "n_spots_with_archetype": len(valid),
        "enrichment_rows": len(enrichment),
        "donor_tests": donor_tests.to_dict(orient="records"),
    }
    (OUT / "v18_niche_archetype_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print("\nK selection:")
    print(k_metrics.to_string(index=False))
    print("\nArchetype annotation:")
    print(annotation.to_string(index=False))
    print("\nEnrichment:")
    print(enrichment.to_string(index=False))
    print("\nDonor tests:")
    print(donor_tests.to_string(index=False))


if __name__ == "__main__":
    main()
