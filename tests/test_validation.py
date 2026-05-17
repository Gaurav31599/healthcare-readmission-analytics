import pandas as pd

from healthcare_readmission.validation import patient_safe_temporal_split


def test_patient_safe_temporal_split_has_no_patient_overlap():
    df = pd.DataFrame(
        {
            "subject_id": [1, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            "hadm_id": list(range(10)),
            "admit_time": pd.date_range("2020-01-01", periods=10, freq="D"),
            "readmitted_30d": [0, 1, 0, 0, 1, 0, 1, 0, 0, 1],
        }
    )

    split = patient_safe_temporal_split(df, train_fraction=0.5, calibration_fraction=0.25)

    train_ids = set(split.train["subject_id"])
    calibration_ids = set(split.calibration["subject_id"])
    test_ids = set(split.test["subject_id"])
    assert not train_ids & calibration_ids
    assert not train_ids & test_ids
    assert not calibration_ids & test_ids
    assert split.train["admit_time"].min() <= split.calibration["admit_time"].min()
    assert split.calibration["admit_time"].min() <= split.test["admit_time"].min()
