from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    train: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame
    train_end: pd.Timestamp
    calibration_end: pd.Timestamp


def patient_safe_temporal_split(
    df: pd.DataFrame,
    *,
    patient_col: str = "subject_id",
    time_col: str = "admit_time",
    train_fraction: float = 0.6,
    calibration_fraction: float = 0.2,
) -> TemporalSplit:
    """Split chronologically and remove patient overlap across windows.

    The first admission timestamp per patient defines that patient's assignment.
    This avoids putting the same patient in multiple validation windows while
    preserving temporal ordering.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 <= calibration_fraction < 1:
        raise ValueError("calibration_fraction must be between 0 and 1")
    if train_fraction + calibration_fraction >= 1:
        raise ValueError("train_fraction + calibration_fraction must be below 1")
    if patient_col not in df or time_col not in df:
        raise KeyError(f"DataFrame must include {patient_col!r} and {time_col!r}")

    data = df.copy()
    data[time_col] = pd.to_datetime(data[time_col], errors="raise")
    data = data.sort_values([time_col, patient_col]).reset_index(drop=True)

    patient_first_time = (
        data.groupby(patient_col, as_index=False)[time_col]
        .min()
        .sort_values([time_col, patient_col])
        .reset_index(drop=True)
    )
    n_patients = len(patient_first_time)
    if n_patients < 3:
        raise ValueError("At least three patients are required for train/calibration/test")

    train_cut = max(1, int(n_patients * train_fraction))
    calibration_cut = max(train_cut + 1, int(n_patients * (train_fraction + calibration_fraction)))
    calibration_cut = min(calibration_cut, n_patients - 1)

    train_patients = set(patient_first_time.iloc[:train_cut][patient_col])
    calibration_patients = set(patient_first_time.iloc[train_cut:calibration_cut][patient_col])
    test_patients = set(patient_first_time.iloc[calibration_cut:][patient_col])

    train = data[data[patient_col].isin(train_patients)].copy()
    calibration = data[data[patient_col].isin(calibration_patients)].copy()
    test = data[data[patient_col].isin(test_patients)].copy()

    _assert_disjoint_patients(train, calibration, test, patient_col)
    return TemporalSplit(
        train=train,
        calibration=calibration,
        test=test,
        train_end=patient_first_time.iloc[train_cut - 1][time_col],
        calibration_end=patient_first_time.iloc[calibration_cut - 1][time_col],
    )


def _assert_disjoint_patients(
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    test: pd.DataFrame,
    patient_col: str,
) -> None:
    train_ids = set(train[patient_col])
    calibration_ids = set(calibration[patient_col])
    test_ids = set(test[patient_col])
    if train_ids & calibration_ids or train_ids & test_ids or calibration_ids & test_ids:
        raise AssertionError("Patient overlap detected across validation windows")
