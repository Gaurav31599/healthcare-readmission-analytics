from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


IDENTIFIER_COLUMNS = {"subject_id", "hadm_id"}
TIME_COLUMNS = {"admit_time", "discharge_time", "next_admittime"}
LABEL_COLUMNS = {"readmitted_30d", "label", "target"}
POST_OUTCOME_COLUMNS = {"days_to_readmission", "readmission_date", "future_admission_count"}


@dataclass(frozen=True)
class FeatureSpec:
    numeric_columns: list[str]
    categorical_columns: list[str]
    target_column: str = "readmitted_30d"


def infer_feature_spec(df: pd.DataFrame, target_column: str = "readmitted_30d") -> FeatureSpec:
    """Infer model features while excluding identifiers, labels, and known leakage columns."""
    excluded = IDENTIFIER_COLUMNS | TIME_COLUMNS | LABEL_COLUMNS | POST_OUTCOME_COLUMNS
    candidate_columns = [col for col in df.columns if col not in excluded and col != target_column]
    numeric_columns = [
        col for col in candidate_columns if pd.api.types.is_numeric_dtype(df[col])
    ]
    categorical_columns = [col for col in candidate_columns if col not in numeric_columns]
    return FeatureSpec(
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        target_column=target_column,
    )


def build_preprocessor(spec: FeatureSpec):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, spec.numeric_columns),
            ("categorical", categorical_pipeline, spec.categorical_columns),
        ]
    )


def split_xy(df: pd.DataFrame, spec: FeatureSpec) -> tuple[pd.DataFrame, pd.Series]:
    feature_columns = spec.numeric_columns + spec.categorical_columns
    return df[feature_columns], df[spec.target_column].astype(int)
