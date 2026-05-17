# Demo Insights Summary

These insights are generated from the MIMIC-III demo CSV pipeline outputs. The
sample is intentionally small, so the results should be presented as a workflow
demonstration rather than model-performance evidence.

## Cohort

- The CSV extraction produced 88 eligible adult admissions.
- The observed 30-day readmission rate in the extracted cohort is 12.5%.
- The temporal test window contains 28 encounters with a 14.3% observed
  readmission rate.
- Most eligible admissions are emergency admissions: 79 of 88 encounters.

## Trends

- Pneumonia and sepsis are the most common listed admission diagnoses in the demo
  cohort, with 8 admissions each.
- Shortness of breath appears in 3 admissions and has a 33.3% readmission rate in
  this tiny sample.
- Risk scores in the test set range from 3.8% to 23.7%, which supports ranking
  but is too compressed for real operational triage without full-data retraining.

## Model Readout

- ROC AUC: 0.458
- Average precision: 0.184
- Brier score: 0.132

The model readout is intentionally framed as a pipeline check. With only 28 test
encounters, calibration bins and subgroup rates are unstable.

## Portfolio Angle

The strongest story is not the demo metric value. The strongest story is the
engineering discipline: MIMIC-style cohort construction, leakage-safe feature
logic, patient-safe temporal validation, calibration outputs, Tableau exports,
scenario analysis, and an interactive Streamlit/Plotly decision-support app.
