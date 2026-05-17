from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from healthcare_readmission.scenario import ScenarioInputs, run_scenario


DEMO_REPORT_DIR = PROJECT_ROOT / "reports" / "demo"
FEATURES_PATH = DEMO_REPORT_DIR / "readmission_features.csv"
PREDICTIONS_PATH = DEMO_REPORT_DIR / "predictions.csv"
EVALUATION_PATH = DEMO_REPORT_DIR / "evaluation.csv"
CALIBRATION_PATH = DEMO_REPORT_DIR / "tableau" / "calibration_bins.csv"


st.set_page_config(
    page_title="Readmission Analytics",
    page_icon="",
    layout="wide",
)


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features = pd.read_csv(FEATURES_PATH, parse_dates=["admit_time", "discharge_time", "next_admittime"])
    predictions = pd.read_csv(PREDICTIONS_PATH, parse_dates=["admit_time", "discharge_time"])
    evaluation = pd.read_csv(EVALUATION_PATH)
    calibration = pd.read_csv(CALIBRATION_PATH)
    return features, predictions, evaluation, calibration


def main() -> None:
    features, predictions, evaluation, calibration = load_data()
    scored = predictions.merge(
        features.drop(columns=["admit_time", "discharge_time"], errors="ignore"),
        on=["subject_id", "hadm_id"],
        how="left",
    )

    st.title("Healthcare Readmission Analytics")
    st.caption("MIMIC-III demo dataset. Pipeline demonstration only; not deployable clinical evidence.")

    render_kpis(features, predictions, evaluation)
    render_tabs(features, predictions, scored, calibration)


def render_kpis(features: pd.DataFrame, predictions: pd.DataFrame, evaluation: pd.DataFrame) -> None:
    metrics = evaluation.iloc[0]
    cohort_rate = features["readmitted_30d"].mean()
    test_rate = predictions["actual_readmitted_30d"].mean()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Eligible admissions", f"{len(features):,}")
    c2.metric("Cohort readmission rate", f"{cohort_rate:.1%}")
    c3.metric("Temporal test rows", f"{int(metrics['test_rows']):,}")
    c4.metric("Test readmission rate", f"{test_rate:.1%}")
    c5.metric("Brier score", f"{metrics['brier_score']:.3f}")


def render_tabs(
    features: pd.DataFrame,
    predictions: pd.DataFrame,
    scored: pd.DataFrame,
    calibration: pd.DataFrame,
) -> None:
    overview, model, scenario, ai = st.tabs(
        ["Cohort Trends", "Model Performance", "Scenario Engine", "NVIDIA NIM Insights"]
    )
    with overview:
        render_cohort_trends(features)
    with model:
        render_model_performance(predictions, scored, calibration)
    with scenario:
        render_scenario(predictions)
    with ai:
        render_ai_insights(features, predictions, calibration)


def render_cohort_trends(features: pd.DataFrame) -> None:
    monthly = (
        features.assign(month=features["admit_time"].dt.to_period("M").dt.to_timestamp())
        .groupby("month")
        .agg(admissions=("hadm_id", "count"), readmission_rate=("readmitted_30d", "mean"))
        .reset_index()
    )
    left, right = st.columns([1.4, 1])
    with left:
        fig = go.Figure()
        fig.add_bar(x=monthly["month"], y=monthly["admissions"], name="Admissions")
        fig.add_scatter(
            x=monthly["month"],
            y=monthly["readmission_rate"],
            name="Readmission rate",
            yaxis="y2",
            mode="lines+markers",
        )
        fig.update_layout(
            title="Admissions and 30-Day Readmission Rate Over Shifted Demo Time",
            yaxis_title="Admissions",
            yaxis2={"title": "Readmission rate", "overlaying": "y", "side": "right", "tickformat": ".0%"},
            legend={"orientation": "h"},
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        by_type = (
            features.groupby("admission_type")
            .agg(admissions=("hadm_id", "count"), readmission_rate=("readmitted_30d", "mean"))
            .reset_index()
            .sort_values("admissions", ascending=False)
        )
        fig = px.bar(
            by_type,
            x="admissions",
            y="admission_type",
            color="readmission_rate",
            orientation="h",
            title="Admission Type Mix",
            color_continuous_scale="Tealrose",
        )
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(
            features,
            x="readmitted_30d",
            y="lab_count_pre_discharge",
            points="all",
            title="Pre-Discharge Lab Volume by Outcome",
            labels={"readmitted_30d": "Readmitted within 30 days", "lab_count_pre_discharge": "Lab count"},
        )
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.scatter(
            features,
            x="age_at_admit",
            y="diagnosis_count",
            color="readmitted_30d",
            size="icu_hours",
            hover_data=["subject_id", "hadm_id", "admission_type"],
            title="Age, Diagnosis Burden, and ICU Hours",
            color_continuous_scale="RdBu",
        )
        st.plotly_chart(fig, use_container_width=True)


def render_model_performance(
    predictions: pd.DataFrame,
    scored: pd.DataFrame,
    calibration: pd.DataFrame,
) -> None:
    left, right = st.columns(2)
    with left:
        fig = px.histogram(
            predictions,
            x="predicted_readmission_risk",
            color="actual_readmitted_30d",
            nbins=16,
            barmode="overlay",
            title="Predicted Risk Distribution",
            labels={"predicted_readmission_risk": "Predicted readmission risk"},
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = go.Figure()
        fig.add_scatter(
            x=calibration["mean_predicted_risk"],
            y=calibration["observed_readmission_rate"],
            mode="markers+lines",
            name="Demo bins",
            text=calibration["encounters"],
        )
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration")
        fig.update_layout(
            title="Calibration: Predicted vs Observed",
            xaxis_title="Mean predicted risk",
            yaxis_title="Observed readmission rate",
            xaxis_tickformat=".0%",
            yaxis_tickformat=".0%",
        )
        st.plotly_chart(fig, use_container_width=True)

    ranked = scored.sort_values("predicted_readmission_risk", ascending=False)
    st.subheader("Highest-Risk Test Encounters")
    st.dataframe(
        ranked[
            [
                "subject_id",
                "hadm_id",
                "predicted_readmission_risk",
                "actual_readmitted_30d",
                "age_at_admit",
                "admission_type",
                "diagnosis_count",
                "lab_count_pre_discharge",
                "icu_hours",
            ]
        ].head(12),
        use_container_width=True,
        hide_index=True,
    )


def render_scenario(predictions: pd.DataFrame) -> None:
    st.subheader("Finance and Staffing Scenario")
    c1, c2, c3 = st.columns(3)
    threshold = c1.slider("Intervention threshold", 0.01, 0.50, 0.08, 0.01)
    avoidable_rate = c2.slider("Avoidable readmission rate", 0.01, 0.40, 0.12, 0.01)
    readmission_cost = c3.number_input("Average readmission cost", 1000, 50000, 15200, 500)
    c4, c5 = st.columns(2)
    intervention_cost = c4.number_input("Intervention cost per patient", 0, 5000, 180, 25)
    nurse_hours = c5.number_input("Nurse hours per patient", 0.0, 10.0, 1.5, 0.25)

    summary = run_scenario(
        predictions,
        ScenarioInputs(
            intervention_threshold=threshold,
            avoidable_readmission_rate=avoidable_rate,
            readmission_cost=float(readmission_cost),
            intervention_cost_per_patient=float(intervention_cost),
            nurse_hours_per_patient=float(nurse_hours),
            weekly_nurse_capacity_hours=32.0,
        ),
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Flagged patients", f"{summary.eligible_patients:,}")
    m2.metric("Expected avoided readmissions", f"{summary.expected_avoided_readmissions:.2f}")
    m3.metric("Net savings", f"${summary.net_savings:,.0f}")
    m4.metric("Nurse FTE required", f"{summary.nurse_fte_required:.2f}")

    curve = []
    for candidate in [x / 100 for x in range(1, 31)]:
        result = run_scenario(
            predictions,
            ScenarioInputs(
                intervention_threshold=candidate,
                avoidable_readmission_rate=avoidable_rate,
                readmission_cost=float(readmission_cost),
                intervention_cost_per_patient=float(intervention_cost),
                nurse_hours_per_patient=float(nurse_hours),
            ),
        )
        curve.append({"threshold": candidate, **result.__dict__})
    curve_df = pd.DataFrame(curve)
    fig = px.line(
        curve_df,
        x="threshold",
        y=["eligible_patients", "net_savings", "nurse_hours_required"],
        title="Scenario Sensitivity by Intervention Threshold",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_ai_insights(features: pd.DataFrame, predictions: pd.DataFrame, calibration: pd.DataFrame) -> None:
    st.write(
        "Optional NVIDIA NIM integration. Set `NVIDIA_API_KEY` in your environment; the app never asks you to paste it into the UI."
    )
    model = st.text_input("NIM model", os.getenv("NVIDIA_NIM_MODEL", "meta/llama-3.1-70b-instruct"))
    timeout_seconds = st.slider("NIM timeout seconds", 15, 180, int(os.getenv("NVIDIA_NIM_TIMEOUT", "90")), 15)
    if st.button("Generate executive insight memo"):
        summary = build_summary_payload(features, predictions, calibration)
        with st.spinner("Calling NVIDIA NIM..."):
            memo = call_nvidia_nim(summary, model, timeout_seconds)
        st.markdown(memo)
    else:
        st.markdown(local_insights(features, predictions))


def build_summary_payload(features: pd.DataFrame, predictions: pd.DataFrame, calibration: pd.DataFrame) -> dict:
    return {
        "cohort_rows": int(len(features)),
        "cohort_readmission_rate": round(float(features["readmitted_30d"].mean()), 4),
        "test_rows": int(len(predictions)),
        "test_readmission_rate": round(float(predictions["actual_readmitted_30d"].mean()), 4),
        "risk_min": round(float(predictions["predicted_readmission_risk"].min()), 4),
        "risk_max": round(float(predictions["predicted_readmission_risk"].max()), 4),
        "top_calibration_bins": calibration.tail(3).to_dict(orient="records"),
    }


def call_nvidia_nim(summary: dict, model: str, timeout_seconds: int) -> str:
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        return local_insights_from_summary(summary) + "\n\nSet `NVIDIA_API_KEY` to enable NVIDIA NIM-generated narrative."
    base_url = os.getenv("NVIDIA_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
    try:
        response = requests.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You write concise healthcare analytics insight memos. Be honest about demo-data limitations.",
                    },
                    {
                        "role": "user",
                        "content": "Create 5 recruiter-friendly insights from this readmission demo summary:\n"
                        + json.dumps(summary, indent=2),
                    },
                ],
                "temperature": 0.2,
                "max_tokens": 450,
            },
            timeout=timeout_seconds,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except requests.Timeout:
        return (
            local_insights_from_summary(summary)
            + f"\n\nNVIDIA NIM timed out after {timeout_seconds} seconds. Try a smaller/faster model, raise the timeout slider, or rerun in a few minutes."
        )
    except requests.RequestException as exc:
        return (
            local_insights_from_summary(summary)
            + f"\n\nNVIDIA NIM request failed: `{exc}`. Check `NVIDIA_API_KEY`, `NVIDIA_NIM_MODEL`, and `NVIDIA_NIM_BASE_URL`."
        )


def local_insights(features: pd.DataFrame, predictions: pd.DataFrame) -> str:
    return local_insights_from_summary(build_summary_payload(features, predictions, pd.DataFrame()))


def local_insights_from_summary(summary: dict) -> str:
    return f"""
**Baseline insights**

- The extracted demo cohort contains **{summary['cohort_rows']} eligible admissions** with a **{summary['cohort_readmission_rate']:.1%}** observed 30-day readmission rate.
- The temporal holdout contains **{summary['test_rows']} encounters**, so model metrics should be treated as pipeline checks rather than stable performance estimates.
- Predicted risks range from **{summary['risk_min']:.1%}** to **{summary['risk_max']:.1%}**, which is useful for ranking but too compressed for operational triage without full-data retraining.
- Calibration is visibly noisy because each bin contains only a few encounters.
- The strongest portfolio claim is the engineering pattern: patient-safe temporal validation, leakage controls, calibration outputs, scenario modelling, and Tableau-ready exports.
"""


if __name__ == "__main__":
    main()
