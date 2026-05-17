from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from healthcare_readmission.exports import write_tableau_exports
from healthcare_readmission.features import infer_feature_spec
from healthcare_readmission.scenario import ScenarioInputs, run_scenario
from healthcare_readmission.validation import patient_safe_temporal_split


@dataclass(frozen=True)
class DemoModelReport:
    roc_auc: float
    average_precision: float
    brier_score: float
    train_rows: int
    calibration_rows: int
    test_rows: int
    train_end: str
    calibration_end: str


def run_demo_analysis(feature_csv: str | Path, output_dir: str | Path) -> DemoModelReport:
    """Run a no-external-ML-dependency demo analysis for the small MIMIC demo CSVs.

    The main project model remains the scikit-learn calibrated pipeline. This
    fallback keeps the demo reproducible in lightweight environments by fitting a
    transparent, smoothed empirical risk model on the temporal training window.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(feature_csv, parse_dates=["admit_time", "discharge_time"])
    split = patient_safe_temporal_split(df)
    spec = infer_feature_spec(df)
    model = EmpiricalRiskModel(spec.numeric_columns, spec.categorical_columns)
    model.fit(split.train, spec.target_column)
    model.calibrate(split.calibration, spec.target_column)

    predictions = split.test[["subject_id", "hadm_id", "admit_time", "discharge_time"]].copy()
    predictions["actual_readmitted_30d"] = split.test[spec.target_column].astype(int).to_numpy()
    predictions["predicted_readmission_risk"] = model.predict(split.test)
    predictions.to_csv(output_path / "predictions.csv", index=False)

    report = DemoModelReport(
        roc_auc=_roc_auc(predictions["actual_readmitted_30d"], predictions["predicted_readmission_risk"]),
        average_precision=_average_precision(
            predictions["actual_readmitted_30d"],
            predictions["predicted_readmission_risk"],
        ),
        brier_score=_brier_score(
            predictions["actual_readmitted_30d"],
            predictions["predicted_readmission_risk"],
        ),
        train_rows=len(split.train),
        calibration_rows=len(split.calibration),
        test_rows=len(split.test),
        train_end=str(split.train_end),
        calibration_end=str(split.calibration_end),
    )
    pd.DataFrame([report.__dict__]).to_csv(output_path / "evaluation.csv", index=False)

    scenario = run_scenario(predictions, ScenarioInputs())
    pd.DataFrame([scenario.__dict__]).to_csv(output_path / "scenario_summary.csv", index=False)
    write_tableau_exports(predictions, scenario, output_path / "tableau")
    return report


class EmpiricalRiskModel:
    def __init__(self, numeric_columns: list[str], categorical_columns: list[str]) -> None:
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns
        self.base_logit = 0.0
        self.numeric_stats: dict[str, tuple[float, float, float]] = {}
        self.category_effects: dict[str, dict[str, float]] = {}
        self.calibration_intercept = 0.0
        self.calibration_slope = 1.0

    def fit(self, df: pd.DataFrame, target_column: str) -> None:
        y = df[target_column].astype(float)
        base_rate = _clip_probability(float(y.mean()))
        self.base_logit = _logit(base_rate)
        for col in self.numeric_columns:
            values = pd.to_numeric(df[col], errors="coerce")
            mean = float(values.mean()) if values.notna().any() else 0.0
            std = float(values.std()) if values.std() and not np.isnan(values.std()) else 1.0
            standardized = ((values.fillna(mean) - mean) / std).clip(-3, 3)
            coef = float(np.cov(standardized, y, bias=True)[0, 1]) if len(df) > 1 else 0.0
            self.numeric_stats[col] = (mean, std, float(np.clip(coef * 2.0, -1.0, 1.0)))
        for col in self.categorical_columns:
            effects = {}
            grouped = df.assign(_target=y).groupby(col, dropna=False)["_target"].agg(["mean", "count"])
            for category, row in grouped.iterrows():
                smoothed = (row["mean"] * row["count"] + base_rate * 5) / (row["count"] + 5)
                effects[str(category)] = _logit(_clip_probability(float(smoothed))) - self.base_logit
            self.category_effects[col] = effects

    def calibrate(self, df: pd.DataFrame, target_column: str) -> None:
        if df.empty:
            return
        raw_logits = _logit(np.array(self.predict(df, calibrated=False)))
        y = df[target_column].astype(float).to_numpy()
        best = (float("inf"), 0.0, 1.0)
        for intercept in np.linspace(-2, 2, 41):
            for slope in np.linspace(0.25, 3.0, 56):
                pred = _sigmoid(intercept + slope * raw_logits)
                loss = _brier_score(y, pred)
                if loss < best[0]:
                    best = (loss, float(intercept), float(slope))
        self.calibration_intercept = best[1]
        self.calibration_slope = best[2]

    def predict(self, df: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        logits = np.full(len(df), self.base_logit, dtype=float)
        for col, (mean, std, coef) in self.numeric_stats.items():
            values = pd.to_numeric(df[col], errors="coerce").fillna(mean)
            logits += (((values - mean) / std).clip(-3, 3).to_numpy() * coef)
        for col, effects in self.category_effects.items():
            logits += df[col].astype(str).map(effects).fillna(0.0).to_numpy()
        if calibrated:
            logits = self.calibration_intercept + self.calibration_slope * logits
        return _sigmoid(logits)


def _sigmoid(value):
    return 1 / (1 + np.exp(-value))


def _logit(value):
    value = np.clip(value, 1e-6, 1 - 1e-6)
    return np.log(value / (1 - value))


def _clip_probability(value: float) -> float:
    return float(np.clip(value, 1e-6, 1 - 1e-6))


def _brier_score(y_true, y_score) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    return float(np.mean((y_score - y_true) ** 2))


def _roc_auc(y_true, y_score) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    positives = y_score[y_true == 1]
    negatives = y_score[y_true == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    comparisons = [(pos > neg) + 0.5 * (pos == neg) for pos in positives for neg in negatives]
    return float(np.mean(comparisons))


def _average_precision(y_true, y_score) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.sum() == 0:
        return float("nan")
    order = np.argsort(-y_score)
    sorted_true = y_true[order]
    precision_at_k = np.cumsum(sorted_true) / (np.arange(len(sorted_true)) + 1)
    return float((precision_at_k * sorted_true).sum() / sorted_true.sum())
