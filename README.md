# Healthcare Readmission Analytics

Portfolio-grade analytics project for hospital readmission risk modelling with a
leakage-safe feature pipeline, patient-safe temporal validation, calibration, and
finance/staffing scenario analysis.

This repository is designed for MIMIC-III-style data, but it does not include or
redistribute MIMIC-III data. Access to MIMIC-III requires credentialing through
PhysioNet, and all examples here assume you run the SQL scripts inside an
approved environment.

## Project Structure

```text
sql/
  01_index_admissions.sql        Cohort definition for eligible index stays
  02_readmission_labels.sql      30-day readmission outcome labels
  03_feature_snapshot.sql        Pre-discharge feature snapshot
src/healthcare_readmission/
  features.py                    Leakage-safe feature preparation
  validation.py                  Patient-safe temporal split utilities
  modeling.py                    Training, calibration, evaluation helpers
  scenario.py                    Finance and staffing scenario engine
  exports.py                     Tableau-ready CSV exports
docs/
  model_card.md                  Model card template and current project card
  assumptions_register.md        Explicit modelling and scenario assumptions
  limitations_mimic_iii.md       MIMIC-III-specific limitations
tests/
  test_scenario.py
  test_validation.py
```

## Why Temporal Validation Matters

Random train/test splitting is not appropriate for readmission modelling because
it can put the same patient, care period, or future practice patterns into both
training and test data. That makes the model look better than it is. This project
uses a chronological split by `admit_time` and guards against patient overlap
between train, calibration, and test windows.

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

Train on an extracted cohort CSV:

```powershell
python -m healthcare_readmission.cli train `
  --input data/processed/readmission_features.csv `
  --output-dir artifacts
```

Create Tableau-ready outputs:

```powershell
python -m healthcare_readmission.cli export-tableau `
  --predictions artifacts/predictions.csv `
  --scenario artifacts/scenario_summary.csv `
  --output-dir exports/tableau
```

Run the included MIMIC-III demo CSVs end to end:

```powershell
python -m healthcare_readmission.cli prepare-csv `
  --input-dir C:\Users\varua\Downloads\mimic-iii-clinical-database-demo-1.4 `
  --output data/processed/readmission_features.csv

python -m healthcare_readmission.cli run-demo `
  --features data/processed/readmission_features.csv `
  --output-dir artifacts/demo
```

The `run-demo` command uses a transparent dependency-light empirical model so
the small public demo can produce predictions and Tableau CSVs even before
installing scikit-learn. For a portfolio write-up, treat those outputs as a
pipeline demonstration rather than performance evidence.

Launch the interactive Plotly and Streamlit dashboard:

```powershell
streamlit run app/streamlit_app.py
```

The dashboard reads committed demo outputs from `reports/demo/`, so it can run
from a GitHub clone without access to the raw MIMIC-III demo CSVs.

Optional NVIDIA NIM narrative insights:

```powershell
$env:NVIDIA_API_KEY="your-token"
$env:NVIDIA_NIM_MODEL="meta/llama-3.1-70b-instruct"
streamlit run app/streamlit_app.py
```

The app calls NVIDIA NIM through its OpenAI-compatible `/v1/chat/completions`
endpoint and keeps the token in your local environment instead of the repo.

## Current Status

The repository provides production-shaped scaffolding and tested core utilities.
Before making claims in a portfolio or interview, run the SQL extraction against
credentialed data, validate the label logic with a clinician or domain reviewer,
and record dataset-specific caveats in the assumptions register.
