from __future__ import annotations
import os

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from v18_niche_archetype import (
    FEATURES,
    annotate_clusters,
    enrichment_tests,
)


V18 = Path(os.path.expandvars("%USERPROFILE%/Desktop/outputs/revision_v17_novelty_20261125/v18_stats_bridge_20261126"))
OUT = V18 / "analysis"
SPOTS = OUT / "v18_niche_archetype_spot_assignments.tsv.gz"


def main() -> None:
    spots = pd.read_csv(SPOTS, sep="\t")
    feature_columns = [f"neighbor_{feature}" for feature in FEATURES]
    train = spots.loc[spots["cohort"].eq("GSE270678")].copy()
    scaler = StandardScaler().fit(train[feature_columns])
    model = KMeans(
        n_clusters=4,
        random_state=20261126,
        n_init=50,
        max_iter=800,
    ).fit(scaler.transform(train[feature_columns]))
    spots["archetype"] = model.predict(scaler.transform(spots[feature_columns]))
    annotation = annotate_clusters(spots, 4)
    annotation.to_csv(
        OUT / "v18_niche_k4_annotation.tsv", sep="\t", index=False
    )
    enrichments = []
    donor_counts = []
    for cohort, frame in spots.groupby("cohort"):
        enrichment, donor = enrichment_tests(frame, cohort)
        enrichments.append(enrichment)
        donor_counts.append(donor)
    enrichment = pd.concat(enrichments, ignore_index=True)
    donor_counts = pd.concat(donor_counts, ignore_index=True)
    enrichment.to_csv(
        OUT / "v18_niche_k4_enrichment.tsv", sep="\t", index=False
    )
    donor_counts.to_csv(
        OUT / "v18_niche_k4_donor_counts.tsv", sep="\t", index=False
    )
    donor_tests = []
    for cohort, frame in enrichment.groupby("cohort"):
        top = frame.sort_values(
            "fraction_of_all_FISUS_high", ascending=False
        ).iloc[0]
        top_archetype = int(top["archetype"])
        donors = donor_counts.loc[
            donor_counts["cohort"].eq(cohort)
            & donor_counts["archetype"].eq(top_archetype)
        ]
        donors = donors.loc[
            donors["n_FISUS_high"].ge(3)
            & donors["n_FISUS_low"].ge(3)
        ]
        difference = (
            donors["fraction_high_in_archetype"]
            - donors["fraction_low_in_archetype"]
        ).dropna()
        donor_tests.append(
            {
                "cohort": cohort,
                "top_archetype": top_archetype,
                "n_donors": len(difference),
                "mean_fraction_difference": float(difference.mean()),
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
        OUT / "v18_niche_k4_donor_tests.tsv", sep="\t", index=False
    )
    summary = {
        "status": "sensitivity",
        "training_cohort": "GSE270678",
        "test_cohort": "GSE251950",
        "k": 4,
        "donor_tests": donor_tests.to_dict(orient="records"),
    }
    (OUT / "v18_niche_k4_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print("\nAnnotation:")
    print(annotation.to_string(index=False))
    print("\nEnrichment:")
    print(enrichment.to_string(index=False))


if __name__ == "__main__":
    main()
