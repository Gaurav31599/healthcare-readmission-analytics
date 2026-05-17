# Limitations Around MIMIC-III

MIMIC-III is valuable for reproducible healthcare analytics, but portfolio claims
need careful wording:

- It is a retrospective research dataset from a single academic medical center.
- It is ICU-heavy and does not represent all inpatient populations.
- Dates are shifted, so calendar seasonality and policy-timeline analysis are
  limited.
- Coding practices, care pathways, and discharge planning may differ from current
  practice.
- Protected health information cannot be exported from credentialed environments.
- A model trained on MIMIC-III should not be presented as deployable without
  external validation, governance review, monitoring, and local calibration.

Recommended portfolio language: "Built a reproducible readmission analytics
pipeline using MIMIC-III-style data, with patient-safe temporal validation and
explicit limitations. This is a retrospective modelling exercise, not a deployed
clinical tool."
