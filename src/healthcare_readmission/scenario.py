from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ScenarioInputs:
    intervention_threshold: float = 0.30
    avoidable_readmission_rate: float = 0.12
    readmission_cost: float = 15200.0
    intervention_cost_per_patient: float = 180.0
    nurse_hours_per_patient: float = 1.5
    weekly_nurse_capacity_hours: float = 32.0


@dataclass(frozen=True)
class ScenarioSummary:
    eligible_patients: int
    expected_avoided_readmissions: float
    gross_savings: float
    intervention_cost: float
    net_savings: float
    nurse_hours_required: float
    nurse_fte_required: float


def run_scenario(
    predictions: pd.DataFrame,
    inputs: ScenarioInputs = ScenarioInputs(),
    risk_col: str = "predicted_readmission_risk",
) -> ScenarioSummary:
    _validate_inputs(inputs)
    if risk_col not in predictions:
        raise KeyError(f"Missing risk column: {risk_col}")

    eligible = predictions[predictions[risk_col] >= inputs.intervention_threshold]
    eligible_patients = int(len(eligible))
    expected_avoided = float(eligible[risk_col].sum() * inputs.avoidable_readmission_rate)
    gross_savings = expected_avoided * inputs.readmission_cost
    intervention_cost = eligible_patients * inputs.intervention_cost_per_patient
    net_savings = gross_savings - intervention_cost
    nurse_hours = eligible_patients * inputs.nurse_hours_per_patient
    nurse_fte = nurse_hours / inputs.weekly_nurse_capacity_hours if inputs.weekly_nurse_capacity_hours else 0.0

    return ScenarioSummary(
        eligible_patients=eligible_patients,
        expected_avoided_readmissions=expected_avoided,
        gross_savings=gross_savings,
        intervention_cost=intervention_cost,
        net_savings=net_savings,
        nurse_hours_required=nurse_hours,
        nurse_fte_required=nurse_fte,
    )


def scenario_summary_frame(summary: ScenarioSummary) -> pd.DataFrame:
    return pd.DataFrame([summary.__dict__])


def _validate_inputs(inputs: ScenarioInputs) -> None:
    if not 0 <= inputs.intervention_threshold <= 1:
        raise ValueError("intervention_threshold must be between 0 and 1")
    if not 0 <= inputs.avoidable_readmission_rate <= 1:
        raise ValueError("avoidable_readmission_rate must be between 0 and 1")
    for field in (
        "readmission_cost",
        "intervention_cost_per_patient",
        "nurse_hours_per_patient",
        "weekly_nurse_capacity_hours",
    ):
        if getattr(inputs, field) < 0:
            raise ValueError(f"{field} must be non-negative")
