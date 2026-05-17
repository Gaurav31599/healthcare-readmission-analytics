from __future__ import annotations

from pathlib import Path

import pandas as pd


DATE_COLUMNS = {
    "ADMISSIONS": ["admittime", "dischtime", "deathtime", "edregtime", "edouttime"],
    "PATIENTS": ["dob", "dod", "dod_hosp", "dod_ssn"],
    "ICUSTAYS": ["intime", "outtime"],
    "LABEVENTS": ["charttime"],
    "PRESCRIPTIONS": ["startdate", "enddate"],
}


def build_features_from_mimic_demo(input_dir: str | Path) -> pd.DataFrame:
    """Build a leakage-safe readmission feature table from MIMIC-III demo CSVs."""
    input_path = Path(input_dir)
    admissions = _read_csv(input_path, "ADMISSIONS")
    patients = _read_csv(input_path, "PATIENTS")
    icustays = _read_csv(input_path, "ICUSTAYS")
    labevents = _read_csv(input_path, "LABEVENTS")
    diagnoses = _read_csv(input_path, "DIAGNOSES_ICD")
    procedures = _read_csv(input_path, "PROCEDURES_ICD")
    prescriptions = _read_csv(input_path, "PRESCRIPTIONS")

    cohort = _build_cohort(admissions, patients)
    labels = _add_readmission_labels(cohort, admissions)
    features = labels.merge(_icu_features(icustays), on="hadm_id", how="left")
    features = features.merge(_lab_features(labevents, labels), on="hadm_id", how="left")
    features = features.merge(_code_count_features(diagnoses, "diagnosis_count"), on="hadm_id", how="left")
    features = features.merge(_code_count_features(procedures, "procedure_count"), on="hadm_id", how="left")
    features = features.merge(_prescription_features(prescriptions, labels), on="hadm_id", how="left")

    fill_zero = [
        "icu_stay_count",
        "icu_hours",
        "lab_count_pre_discharge",
        "abnormal_lab_share",
        "diagnosis_count",
        "procedure_count",
        "medication_count",
        "unique_medication_count",
    ]
    for col in fill_zero:
        if col in features:
            features[col] = features[col].fillna(0)

    return features.sort_values(["admit_time", "subject_id", "hadm_id"]).reset_index(drop=True)


def _read_csv(input_path: Path, table_name: str) -> pd.DataFrame:
    path = input_path / f"{table_name}.csv"
    date_cols = DATE_COLUMNS.get(table_name, [])
    return pd.read_csv(path, parse_dates=date_cols, low_memory=False)


def _build_cohort(admissions: pd.DataFrame, patients: pd.DataFrame) -> pd.DataFrame:
    cohort = admissions.merge(
        patients[["subject_id", "gender", "dob"]],
        on="subject_id",
        how="left",
    )
    age_years = (cohort["admittime"] - cohort["dob"]).dt.days / 365.25
    cohort["age_at_admit"] = age_years.clip(lower=0, upper=90).round(1)
    cohort = cohort[
        (cohort["age_at_admit"] >= 18)
        & cohort["dischtime"].notna()
        & (cohort["hospital_expire_flag"] == 0)
        & (cohort["admission_type"] != "NEWBORN")
        & ~cohort["discharge_location"].fillna("").str.contains("DEAD", case=False)
    ].copy()
    cohort = cohort.sort_values(["subject_id", "admittime", "hadm_id"])
    cohort["patient_admission_number"] = cohort.groupby("subject_id").cumcount() + 1
    cohort = cohort.rename(columns={"admittime": "admit_time", "dischtime": "discharge_time"})
    keep = [
        "subject_id",
        "hadm_id",
        "admit_time",
        "discharge_time",
        "age_at_admit",
        "gender",
        "admission_type",
        "admission_location",
        "discharge_location",
        "insurance",
        "ethnicity",
        "diagnosis",
        "patient_admission_number",
    ]
    return cohort[keep]


def _add_readmission_labels(cohort: pd.DataFrame, admissions: pd.DataFrame) -> pd.DataFrame:
    next_candidates = admissions[
        ~admissions["admission_type"].isin(["ELECTIVE", "NEWBORN"])
    ][["subject_id", "hadm_id", "admittime"]].rename(
        columns={"hadm_id": "next_hadm_id", "admittime": "next_admittime"}
    )
    rows = []
    for row in cohort.itertuples(index=False):
        candidate = next_candidates[
            (next_candidates["subject_id"] == row.subject_id)
            & (next_candidates["next_hadm_id"] != row.hadm_id)
            & (next_candidates["next_admittime"] > row.discharge_time)
            & (next_candidates["next_admittime"] <= row.discharge_time + pd.Timedelta(days=30))
        ].sort_values("next_admittime")
        next_time = pd.NaT if candidate.empty else candidate.iloc[0]["next_admittime"]
        rows.append((row.hadm_id, next_time, int(pd.notna(next_time))))
    labels = pd.DataFrame(rows, columns=["hadm_id", "next_admittime", "readmitted_30d"])
    return cohort.merge(labels, on="hadm_id", how="left")


def _icu_features(icustays: pd.DataFrame) -> pd.DataFrame:
    if icustays.empty:
        return pd.DataFrame(columns=["hadm_id", "icu_stay_count", "icu_hours"])
    frame = icustays.copy()
    frame["icu_hours"] = (frame["outtime"] - frame["intime"]).dt.total_seconds() / 3600
    return (
        frame.groupby("hadm_id")
        .agg(icu_stay_count=("icustay_id", "count"), icu_hours=("icu_hours", "sum"))
        .reset_index()
    )


def _lab_features(labevents: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    labs = labevents.merge(labels[["hadm_id", "discharge_time"]], on="hadm_id", how="inner")
    labs = labs[labs["charttime"] <= labs["discharge_time"]].copy()
    labs["abnormal_flag"] = labs["flag"].fillna("").str.lower().eq("abnormal").astype(float)
    return (
        labs.groupby("hadm_id")
        .agg(
            lab_count_pre_discharge=("itemid", "count"),
            abnormal_lab_share=("abnormal_flag", "mean"),
        )
        .reset_index()
    )


def _code_count_features(codes: pd.DataFrame, output_col: str) -> pd.DataFrame:
    return (
        codes.groupby("hadm_id")
        .agg(**{output_col: ("icd9_code", "nunique")})
        .reset_index()
    )


def _prescription_features(prescriptions: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    meds = prescriptions.merge(labels[["hadm_id", "discharge_time"]], on="hadm_id", how="inner")
    meds = meds[meds["startdate"] <= meds["discharge_time"]].copy()
    return (
        meds.groupby("hadm_id")
        .agg(
            medication_count=("drug", "count"),
            unique_medication_count=("drug", "nunique"),
        )
        .reset_index()
    )
