import pandas as pd
import pytest

from healthcare_readmission.scenario import ScenarioInputs, run_scenario


def test_scenario_calculates_finance_and_staffing_outputs():
    predictions = pd.DataFrame(
        {
            "predicted_readmission_risk": [0.10, 0.35, 0.50],
        }
    )
    inputs = ScenarioInputs(
        intervention_threshold=0.30,
        avoidable_readmission_rate=0.20,
        readmission_cost=10000.0,
        intervention_cost_per_patient=100.0,
        nurse_hours_per_patient=2.0,
        weekly_nurse_capacity_hours=40.0,
    )

    summary = run_scenario(predictions, inputs)

    assert summary.eligible_patients == 2
    assert summary.expected_avoided_readmissions == pytest.approx(0.17)
    assert summary.gross_savings == pytest.approx(1700.0)
    assert summary.intervention_cost == pytest.approx(200.0)
    assert summary.net_savings == pytest.approx(1500.0)
    assert summary.nurse_hours_required == pytest.approx(4.0)
    assert summary.nurse_fte_required == pytest.approx(0.10)


def test_scenario_rejects_invalid_threshold():
    predictions = pd.DataFrame({"predicted_readmission_risk": [0.40]})

    with pytest.raises(ValueError, match="intervention_threshold"):
        run_scenario(predictions, ScenarioInputs(intervention_threshold=1.5))
