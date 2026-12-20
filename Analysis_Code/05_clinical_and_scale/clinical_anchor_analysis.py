from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, proportional_hazard_test
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


ROOT = Path(
    os.environ.get("FISUS40_WORKSPACE", Path.home() / "FISUS40_WORKSPACE")
)
OUT = ROOT / "work" / "fisus_v26" / "analysis" / "clinical"
OUT.mkdir(parents=True, exist_ok=True)

TCGA_SCORES = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\FISUS40_V19_Review_Corrections_20261126"
    r"\analysis\general\TCGA-STAD_novelty_scores.tsv"
)
TCGA_CLINICAL = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\1115paper1"
    r"\analysis\corrected_20261118\TCGA_STAD_program_scores.tsv"
)
GSE84437_SCORES = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\FISUS40_V19_Review_Corrections_20261126"
    r"\analysis\general\GSE84437_novelty_scores.tsv"
)
GSE84437_CLINICAL = Path(
    fr"{os.environ['USERPROFILE']}\Desktop\outputs\1115paper1"
    r"\analysis\expanded_20261118\GSE84437_program_scores.tsv"
)

CBIO_STUDY = "stad_tcga_pub"
CBIO_PATIENT_ATTRS = [
    "LAUREN_CLASS",
    "EBV_PRESENT",
    "OS_MONTHS",
    "OS_STATUS",
]
CBIO_SAMPLE_ATTRS = ["MOLECULAR_SUBTYPE", "MSI_STATUS"]


def parse_stage(value: object) -> float:
    if not isinstance(value, str) or not value.strip():
        return math.nan
    text = value.upper()
    if "IV" in text:
        return 4.0
    if "III" in text:
        return 3.0
    if "II" in text:
        return 2.0
    if "I" in text:
        return 1.0
    return math.nan


def zscore(series: pd.Series) -> pd.Series:
    return (series - series.mean()) / series.std(ddof=0)


def fetch_clinical(clinical_data_type: str, ids: list[str], attributes: list[str]) -> pd.DataFrame:
    cache = OUT / f"cbioportal_{clinical_data_type.lower()}.json"
    if cache.exists():
        rows = json.loads(cache.read_text(encoding="utf-8"))
    else:
        payload = json.dumps(
            {"attributeIds": attributes, "ids": sorted(set(ids))}
        ).encode("utf-8")
        url = (
            f"https://www.cbioportal.org/api/studies/{CBIO_STUDY}/"
            f"clinical-data/fetch?clinicalDataType={clinical_data_type}"
        )
        last_error = None
        rows = []
        for attempt in range(4):
            try:
                request = urllib.request.Request(
                    url,
                    data=payload,
                    method="POST",
                    headers={
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                        "User-Agent": "Mozilla/5.0",
                    },
                )
                with urllib.request.urlopen(request, timeout=180) as response:
                    rows = json.loads(response.read().decode("utf-8"))
                break
            except Exception as error:
                last_error = error
                time.sleep(4 * (attempt + 1))
        if not rows:
            raise RuntimeError(
                f"cBioPortal clinical fetch failed for {clinical_data_type}: {last_error}"
            )
        cache.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return pd.DataFrame(rows)


def pivot_public_clinical(rows: pd.DataFrame, id_column: str) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame()
    frame = rows.pivot_table(
        index=id_column,
        columns="clinicalAttributeId",
        values="value",
        aggfunc="first",
    ).reset_index()
    frame.columns.name = None
    return frame


def tcga_frame() -> pd.DataFrame:
    scores = pd.read_csv(TCGA_SCORES, sep="\t")
    scores["patientId"] = scores["sampleId"].astype(str).str[:12]
    scores = (
        scores.groupby("patientId", as_index=False)
        .agg(FISUS40=("FISUS40", "mean"), n_samples=("sampleId", "nunique"))
    )
    clinical = pd.read_csv(TCGA_CLINICAL, sep="\t")
    clinical = clinical.loc[
        :,
        [
            "patientId",
            "time",
            "event",
            "age",
            "male",
            "stage_num",
            "HISTOLOGICAL_DIAGNOSIS",
            "GRADE",
            "TREATMENT_OUTCOME_FIRST_COURSE",
            "TREATMENT",
            "TREATMENT_TYPE",
        ],
    ].drop_duplicates("patientId")
    frame = scores.merge(clinical, on="patientId", how="inner")

    patient_ids = frame["patientId"].astype(str).tolist()
    sample_ids = pd.read_csv(TCGA_SCORES, sep="\t")["sampleId"].astype(str).tolist()
    patient_rows = fetch_clinical("PATIENT", patient_ids, CBIO_PATIENT_ATTRS)
    sample_rows = fetch_clinical("SAMPLE", sample_ids, CBIO_SAMPLE_ATTRS)
    patient_public = pivot_public_clinical(patient_rows, "patientId")
    sample_public = pivot_public_clinical(sample_rows, "patientId")
    if not patient_public.empty:
        frame = frame.merge(patient_public, on="patientId", how="left")
    if not sample_public.empty:
        frame = frame.merge(sample_public, on="patientId", how="left")

    histology = frame["HISTOLOGICAL_DIAGNOSIS"].fillna("").str.lower()
    frame["Lauren_histology"] = np.select(
        [
            histology.str.contains("diffuse"),
            histology.str.contains("intestinal"),
        ],
        ["Diffuse", "Intestinal"],
        default="Other/NOS",
    )
    if "LAUREN_CLASS" in frame:
        frame["Lauren"] = frame["LAUREN_CLASS"].fillna(frame["Lauren_histology"])
    else:
        frame["Lauren"] = frame["Lauren_histology"]
    if "EBV_PRESENT" in frame:
        frame["EBV"] = frame["EBV_PRESENT"].astype(str).eq("1").astype(int)
    else:
        frame["EBV"] = np.nan
    if "MSI_STATUS" in frame:
        frame["MSI"] = (
            frame["MSI_STATUS"]
            .astype(str)
            .str.upper()
            .str.contains("MSI")
            .astype(int)
        )
    else:
        frame["MSI"] = np.nan
    if "MOLECULAR_SUBTYPE" in frame:
        frame["molecular_subtype"] = (
            frame["MOLECULAR_SUBTYPE"].astype(str).replace({"nan": np.nan})
        )
    else:
        frame["molecular_subtype"] = np.nan
    frame = frame.loc[
        frame["time"].gt(0)
        & frame["event"].notna()
        & frame["age"].notna()
        & frame["male"].notna()
        & frame["stage_num"].notna()
    ].copy()
    frame["event"] = frame["event"].astype(int)
    frame["FISUS40_z"] = zscore(frame["FISUS40"])
    outcome = frame["TREATMENT_OUTCOME_FIRST_COURSE"].astype(str)
    frame["treatment_response"] = np.select(
        [
            outcome.isin(["Complete Remission/Response", "Partial Remission/Response"]),
            outcome.isin(["Stable Disease", "Progressive Disease"]),
        ],
        [1.0, 0.0],
        default=np.nan,
    )
    return frame


def gse84437_frame() -> pd.DataFrame:
    scores = pd.read_csv(GSE84437_SCORES, sep="\t", index_col=0)
    scores.index.name = "sampleId"
    scores = scores[["FISUS40"]]
    clinical = pd.read_csv(GSE84437_CLINICAL, sep="\t")
    clinical = clinical.rename(columns={"Sample_geo_accession": "sampleId"})
    clinical = clinical[
        ["sampleId", "time", "event", "age", "male", "t_stage", "n_stage"]
    ]
    frame = clinical.merge(scores, on="sampleId", how="inner")
    frame = frame.loc[
        frame["time"].gt(0)
        & frame["event"].notna()
        & frame["age"].notna()
        & frame["male"].notna()
        & frame["t_stage"].notna()
        & frame["n_stage"].notna()
    ].copy()
    frame["event"] = frame["event"].astype(int)
    frame["FISUS40_z"] = zscore(frame["FISUS40"])
    return frame


def cox_models(frame: pd.DataFrame, cohort: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if cohort == "TCGA-STAD":
        adjusted_terms = ["FISUS40_z", "age", "male", "stage_num"]
    else:
        adjusted_terms = ["FISUS40_z", "age", "male", "t_stage", "n_stage"]
    rows = []
    ph_rows = []
    for model_name, terms in (
        ("unadjusted", ["FISUS40_z"]),
        ("adjusted", adjusted_terms),
    ):
        data = frame[["time", "event", *terms]].dropna()
        model = CoxPHFitter()
        model.fit(data, duration_col="time", event_col="event")
        summary = model.summary.loc[["FISUS40_z"]].reset_index()
        summary = summary.rename(columns={"index": "term", "covariate": "term"})
        summary["cohort"] = cohort
        summary["model"] = model_name
        summary["n"] = len(data)
        summary["events"] = int(data["event"].sum())
        summary["c_index"] = float(model.concordance_index_)
        rows.append(summary)
        ph = proportional_hazard_test(
            model, data, time_transform="rank"
        ).summary.loc[["FISUS40_z"]].reset_index()
        ph = ph.rename(columns={"index": "term", "test_statistic": "chi_square"})
        ph["cohort"] = cohort
        ph["model"] = model_name
        ph_rows.append(ph)
    return pd.concat(rows, ignore_index=True), pd.concat(ph_rows, ignore_index=True)


def ols_result(
    frame: pd.DataFrame,
    formula: str,
    term_pattern: str,
    endpoint: str,
    cohort: str,
) -> dict[str, object]:
    data = frame.copy()
    model = smf.ols(formula, data=data).fit(cov_type="HC3")
    omnibus_p = math.nan
    if "C(" in formula:
        pattern = formula.split("C(")[1].split(")")[0].split(",")[0]
        terms = [term for term in model.params.index if term.startswith(f"C({pattern}")]
        if terms:
            omnibus_p = float(model.f_test(" = 0, ".join(terms) + " = 0").pvalue)
    matches = [term for term in model.params.index if term_pattern in term]
    if not matches:
        return {
            "cohort": cohort,
            "endpoint": endpoint,
            "term": term_pattern,
            "n": int(model.nobs),
            "estimate": math.nan,
            "ci_low": math.nan,
            "ci_high": math.nan,
            "p_value": math.nan,
            "omnibus_p": omnibus_p,
        }
    term = matches[0]
    ci = model.conf_int().loc[term]
    return {
        "cohort": cohort,
        "endpoint": endpoint,
        "term": term,
        "n": int(model.nobs),
        "estimate": float(model.params[term]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "p_value": float(model.pvalues[term]),
        "omnibus_p": omnibus_p,
    }


def clinical_associations(
    tcga: pd.DataFrame, gse: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    rows.append(
        ols_result(
            tcga,
            "FISUS40_z ~ age + male + stage_num",
            "stage_num",
            "Clinical stage",
            "TCGA-STAD",
        )
    )
    rows.append(
        ols_result(
            gse,
            "FISUS40_z ~ age + male + t_stage + n_stage",
            "t_stage",
            "Pathological T stage",
            "GSE84437",
        )
    )
    rows.append(
        ols_result(
            gse,
            "FISUS40_z ~ age + male + t_stage + n_stage",
            "n_stage",
            "Pathological N stage",
            "GSE84437",
        )
    )
    if tcga["Lauren"].nunique() > 1:
        rows.append(
            ols_result(
                tcga,
                "FISUS40_z ~ C(Lauren, Treatment('Intestinal')) + age + male + stage_num",
                "Diffuse",
                "Lauren class (diffuse vs intestinal)",
                "TCGA-STAD",
            )
        )
    if tcga["molecular_subtype"].nunique() > 1:
        rows.append(
            ols_result(
                tcga,
                "FISUS40_z ~ C(molecular_subtype) + age + male + stage_num",
                "EBV",
                "TCGA molecular subtype",
                "TCGA-STAD",
            )
        )
        subtype_model = smf.ols(
            "FISUS40_z ~ C(molecular_subtype) + age + male + stage_num",
            data=tcga.loc[tcga["molecular_subtype"].notna()],
        ).fit(cov_type="HC3")
        subtype_model.summary2().tables[1].reset_index().rename(
            columns={"index": "term"}
        ).to_csv(
            OUT / "TCGA_STAD_FISUS40_molecular_subtype_model.tsv",
            sep="\t",
            index=False,
        )
    if tcga["MSI"].notna().any() and tcga["MSI"].nunique() > 1:
        rows.append(
            ols_result(
                tcga,
                "FISUS40_z ~ MSI + age + male + stage_num",
                "MSI",
                "MSI status",
                "TCGA-STAD",
            )
        )
    if tcga["EBV"].notna().any() and tcga["EBV"].nunique() > 1:
        rows.append(
            ols_result(
                tcga,
                "FISUS40_z ~ EBV + age + male + stage_num",
                "EBV",
                "EBV status",
                "TCGA-STAD",
            )
        )
    response_data = tcga.loc[
        tcga["treatment_response"].notna(),
        [
            "treatment_response",
            "FISUS40_z",
            "age",
            "male",
            "stage_num",
        ],
    ].dropna()
    if response_data["treatment_response"].nunique() > 1:
        response_model = smf.logit(
            "treatment_response ~ FISUS40_z + age + male + stage_num",
            data=response_data,
        ).fit(disp=0)
        ci = response_model.conf_int().loc["FISUS40_z"]
        rows.append(
            {
                "cohort": "TCGA-STAD",
                "endpoint": "First-course treatment outcome (complete/partial vs stable/progressive)",
                "term": "FISUS40_z",
                "n": int(response_model.nobs),
                "estimate": float(response_model.params["FISUS40_z"]),
                "ci_low": float(ci.iloc[0]),
                "ci_high": float(ci.iloc[1]),
                "p_value": float(response_model.pvalues["FISUS40_z"]),
                "omnibus_p": math.nan,
            }
        )
        response_model.summary2().tables[1].reset_index().rename(
            columns={"index": "term"}
        ).to_csv(
            OUT / "TCGA_STAD_FISUS40_first_course_response_model.tsv",
            sep="\t",
            index=False,
        )
    result = pd.DataFrame(rows)
    finite = result["p_value"].notna()
    result["FDR"] = np.nan
    if finite.any():
        result.loc[finite, "FDR"] = multipletests(
            result.loc[finite, "p_value"], method="fdr_bh"
        )[1]
    return result


def stage_spearman(frame: pd.DataFrame, stage_column: str, cohort: str) -> dict[str, object]:
    values = frame[[stage_column, "FISUS40"]].dropna()
    result = spearmanr(values[stage_column], values["FISUS40"])
    return {
        "cohort": cohort,
        "stage_variable": stage_column,
        "n": len(values),
        "spearman_rho": float(result.statistic),
        "p_value": float(result.pvalue),
    }


def treatment_outcome_selection(tcga: pd.DataFrame) -> pd.DataFrame:
    frame = tcga.copy()
    frame["outcome_recorded"] = frame["treatment_response"].notna().astype(int)
    rows = []
    variables = (
        ("age", "Age (years)"),
        ("male", "Male sex, proportion"),
        ("stage_num", "Stage level"),
        ("FISUS40_z", "FISUS40 (SD)"),
        ("time", "Recorded survival time (months)"),
        ("event", "Death, proportion"),
    )
    for column, label in variables:
        observed = frame.loc[
            frame["outcome_recorded"].eq(1), column
        ].dropna().astype(float)
        missing = frame.loc[
            frame["outcome_recorded"].eq(0), column
        ].dropna().astype(float)
        pooled_sd = math.sqrt(
            (observed.var(ddof=1) + missing.var(ddof=1)) / 2
        )
        standardized_difference = (
            (observed.mean() - missing.mean()) / pooled_sd
            if pooled_sd
            else math.nan
        )
        standard_error = math.sqrt(
            observed.var(ddof=1) / len(observed)
            + missing.var(ddof=1) / len(missing)
        )
        z_value = (
            (observed.mean() - missing.mean()) / standard_error
            if standard_error
            else 0.0
        )
        p_value = math.erfc(abs(z_value) / math.sqrt(2))
        rows.append(
            {
                "variable": label,
                "n_observed": len(observed),
                "observed_mean": observed.mean(),
                "observed_sd": observed.std(ddof=1),
                "n_missing_outcome": len(missing),
                "missing_mean": missing.mean(),
                "missing_sd": missing.std(ddof=1),
                "standardized_difference": standardized_difference,
                "p_value": p_value,
                "test": "Welch normal approximation",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    tcga = tcga_frame()
    gse = gse84437_frame()
    tcga.to_csv(OUT / "TCGA_STAD_clinical_analysis_dataset.tsv", sep="\t", index=False)
    gse.to_csv(OUT / "GSE84437_clinical_analysis_dataset.tsv", sep="\t", index=False)

    cox_tcga, ph_tcga = cox_models(tcga, "TCGA-STAD")
    cox_gse, ph_gse = cox_models(gse, "GSE84437")
    cox = pd.concat([cox_tcga, cox_gse], ignore_index=True)
    ph = pd.concat([ph_tcga, ph_gse], ignore_index=True)
    cox.to_csv(OUT / "FISUS40_clinical_cox_models.tsv", sep="\t", index=False)
    ph.to_csv(OUT / "FISUS40_clinical_ph_tests.tsv", sep="\t", index=False)

    associations = clinical_associations(tcga, gse)
    associations.to_csv(
        OUT / "FISUS40_clinical_associations.tsv", sep="\t", index=False
    )
    treatment_outcome_selection(tcga).to_csv(
        OUT / "TCGA_STAD_treatment_outcome_selection.tsv",
        sep="\t",
        index=False,
    )
    spearman_rows = pd.DataFrame(
        [
            stage_spearman(tcga, "stage_num", "TCGA-STAD"),
            stage_spearman(gse, "t_stage", "GSE84437"),
            stage_spearman(gse, "n_stage", "GSE84437"),
        ]
    )
    spearman_rows.to_csv(
        OUT / "FISUS40_stage_spearman.tsv", sep="\t", index=False
    )

    subtype_summary = pd.DataFrame()
    if tcga["molecular_subtype"].notna().any():
        subtype_summary = (
            tcga.groupby("molecular_subtype", dropna=False)
            .agg(
                n=("patientId", "size"),
                FISUS40_mean=("FISUS40", "mean"),
                FISUS40_sd=("FISUS40", "std"),
                events=("event", "sum"),
            )
            .reset_index()
        )
        subtype_summary.to_csv(
            OUT / "TCGA_STAD_FISUS40_molecular_subtype_summary.tsv",
            sep="\t",
            index=False,
        )

    lauren_summary = (
        tcga.groupby("Lauren", dropna=False)
        .agg(
            n=("patientId", "size"),
            FISUS40_mean=("FISUS40", "mean"),
            FISUS40_sd=("FISUS40", "std"),
        )
        .reset_index()
    )
    lauren_summary.to_csv(
        OUT / "TCGA_STAD_FISUS40_Lauren_summary.tsv",
        sep="\t",
        index=False,
    )
    print(cox.to_string(index=False))
    print(associations.to_string(index=False))
    print(spearman_rows.to_string(index=False))
    print(subtype_summary.to_string(index=False))


if __name__ == "__main__":
    main()
