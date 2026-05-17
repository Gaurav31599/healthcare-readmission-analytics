from __future__ import annotations

from pathlib import Path

import pandas as pd

from healthcare_readmission.scenario import ScenarioSummary, scenario_summary_frame


def write_tableau_exports(
    predictions: pd.DataFrame,
    scenario: ScenarioSummary,
    output_dir: str | Path,
) -> dict[str, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    patient_risk_path = output_path / "patient_risk_scores.csv"
    scenario_path = output_path / "scenario_summary.csv"
    calibration_path = output_path / "calibration_bins.csv"

    predictions.to_csv(patient_risk_path, index=False)
    scenario_summary_frame(scenario).to_csv(scenario_path, index=False)
    _calibration_bins(predictions).to_csv(calibration_path, index=False)

    return {
        "patient_risk_scores": patient_risk_path,
        "scenario_summary": scenario_path,
        "calibration_bins": calibration_path,
    }


def _calibration_bins(predictions: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    frame = predictions.copy()
    frame["risk_bin"] = pd.qcut(
        frame["predicted_readmission_risk"],
        q=min(bins, frame["predicted_readmission_risk"].nunique()),
        duplicates="drop",
    )
    return (
        frame.groupby("risk_bin", observed=True)
        .agg(
            encounters=("hadm_id", "count"),
            mean_predicted_risk=("predicted_readmission_risk", "mean"),
            observed_readmission_rate=("actual_readmitted_30d", "mean"),
        )
        .reset_index()
    )
