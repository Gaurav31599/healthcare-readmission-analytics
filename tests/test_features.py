import pandas as pd

from healthcare_readmission.features import infer_feature_spec


def test_feature_spec_excludes_identifiers_labels_times_and_future_fields():
    df = pd.DataFrame(
        {
            "subject_id": [1],
            "hadm_id": [10],
            "admit_time": ["2020-01-01"],
            "discharge_time": ["2020-01-05"],
            "next_admittime": ["2020-01-20"],
            "readmitted_30d": [1],
            "days_to_readmission": [15],
            "age_at_admit": [72],
            "admission_type": ["EMERGENCY"],
        }
    )

    spec = infer_feature_spec(df)

    assert spec.numeric_columns == ["age_at_admit"]
    assert spec.categorical_columns == ["admission_type"]
