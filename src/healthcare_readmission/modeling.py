from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

from healthcare_readmission.features import FeatureSpec, build_preprocessor, split_xy
from healthcare_readmission.validation import TemporalSplit

if TYPE_CHECKING:
    from sklearn.calibration import CalibratedClassifierCV


@dataclass(frozen=True)
class EvaluationReport:
    roc_auc: float
    average_precision: float
    brier_score: float


def build_model(spec: FeatureSpec):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(spec)),
            (
                "classifier",
                LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs"),
            ),
        ]
    )


def fit_calibrated_model(split: TemporalSplit, spec: FeatureSpec) -> CalibratedClassifierCV:
    from sklearn.calibration import CalibratedClassifierCV

    base_model = build_model(spec)
    x_train, y_train = split_xy(split.train, spec)
    x_calibration, y_calibration = split_xy(split.calibration, spec)
    base_model.fit(x_train, y_train)

    calibrated = CalibratedClassifierCV(base_model, method="isotonic", cv="prefit")
    calibrated.fit(x_calibration, y_calibration)
    return calibrated


def predict_frame(
    model: CalibratedClassifierCV, df: pd.DataFrame, spec: FeatureSpec
) -> pd.DataFrame:
    x, y = split_xy(df, spec)
    probabilities = model.predict_proba(x)[:, 1]
    output = df[["subject_id", "hadm_id", "admit_time", "discharge_time"]].copy()
    output["actual_readmitted_30d"] = y.to_numpy()
    output["predicted_readmission_risk"] = probabilities
    return output


def evaluate_predictions(predictions: pd.DataFrame) -> EvaluationReport:
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    y_true = predictions["actual_readmitted_30d"]
    y_score = predictions["predicted_readmission_risk"]
    return EvaluationReport(
        roc_auc=roc_auc_score(y_true, y_score),
        average_precision=average_precision_score(y_true, y_score),
        brier_score=brier_score_loss(y_true, y_score),
    )
