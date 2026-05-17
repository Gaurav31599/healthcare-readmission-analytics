# Model Card: 30-Day Hospital Readmission Risk

## Intended Use

This model estimates patient-level 30-day hospital readmission risk at or before
discharge. It is intended for analytics portfolio demonstration, care management
prioritization analysis, and scenario planning. It is not approved for autonomous
clinical decision-making.

## Data

The SQL scripts are written for MIMIC-III-style tables. MIMIC-III is an ICU-heavy
single-health-system research dataset, so results should not be generalized to a
modern hospital population without external validation.

## Target

`readmitted_30d` equals 1 when a non-elective admission for the same patient
occurs within 30 days after discharge. Elective and newborn admissions are
excluded in the label script.

## Validation

The project uses patient-safe temporal validation:

- Patients are assigned to train, calibration, or test based on first admission
  time.
- A patient cannot appear in more than one validation window.
- Calibration uses a held-out chronological window after training and before
  final test evaluation.

Random train/test splitting is intentionally avoided.

## Calibration

The baseline pipeline fits a logistic regression model and then applies isotonic
calibration on the calibration window. Tableau exports include calibration bins
for visual inspection of predicted versus observed risk.

## Metrics

Primary metrics:

- ROC AUC
- Average precision
- Brier score
- Calibration plot by decile

Operational metrics:

- Number of patients flagged above threshold
- Expected avoided readmissions
- Net savings
- Required nurse hours and FTE

## Limitations

This model should be described as a retrospective analytics exercise unless it is
retrained, externally validated, monitored, and reviewed under local governance.
The SQL feature snapshot deliberately excludes future utilization, post-discharge
events, and label-derived fields.
