# Assumptions Register

| ID | Area | Assumption | Risk | How to Validate |
| --- | --- | --- | --- | --- |
| A001 | Cohort | Adult non-newborn admissions with live discharge are eligible. | Exclusions may bias the population. | Review inclusion criteria with clinical stakeholder. |
| A002 | Label | Non-elective readmission within 30 days is an adverse utilization outcome. | Some readmissions are clinically appropriate or planned despite coding. | Audit sample labels against discharge notes and hospital policy. |
| A003 | Features | Only data available by discharge is used. | Late charting timestamps may blur availability. | Compare feature timestamps with operational availability. |
| A004 | Validation | First admission date assigns each patient to a temporal split. | Repeat visitors are evaluated in only one window, reducing sample size. | Report patient and encounter counts by split. |
| A005 | Intervention | A fixed share of predicted readmissions is avoidable. | Savings estimates are sensitive to this rate. | Run sensitivity analysis and compare with program literature. |
| A006 | Finance | Readmission cost is represented by a single average value. | Payer mix and service line variation may change ROI. | Replace with local finance estimates by segment. |
| A007 | Staffing | Nurse capacity is represented by weekly available intervention hours. | Admin time and scheduling constraints may reduce capacity. | Validate with staffing managers. |
