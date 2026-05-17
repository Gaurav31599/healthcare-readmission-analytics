-- Leakage-safe feature snapshot.
-- Features are restricted to data available no later than discharge time.
-- Do not join post-discharge events, future admissions, or label-derived fields.

drop table if exists cohort_feature_snapshot;

create table cohort_feature_snapshot as
with icu_summary as (
    select
        hadm_id,
        count(*) as icu_stay_count,
        sum(extract(epoch from (outtime - intime)) / 3600.0) as icu_hours
    from icustays
    group by hadm_id
),
lab_summary as (
    select
        idx.hadm_id,
        count(*) as lab_count_pre_discharge,
        avg(case when lab.flag = 'abnormal' then 1.0 else 0.0 end) as abnormal_lab_share
    from cohort_readmission_labels idx
    left join labevents lab
      on lab.hadm_id = idx.hadm_id
     and lab.charttime <= idx.dischtime
    group by idx.hadm_id
),
diagnosis_summary as (
    select
        hadm_id,
        count(distinct icd9_code) as diagnosis_count
    from diagnoses_icd
    group by hadm_id
)
select
    lbl.subject_id,
    lbl.hadm_id,
    lbl.admittime as admit_time,
    lbl.dischtime as discharge_time,
    lbl.age_at_admit,
    lbl.gender,
    lbl.admission_type,
    lbl.admission_location,
    lbl.discharge_location,
    lbl.patient_admission_number,
    coalesce(icu.icu_stay_count, 0) as icu_stay_count,
    coalesce(icu.icu_hours, 0.0) as icu_hours,
    coalesce(lab.lab_count_pre_discharge, 0) as lab_count_pre_discharge,
    coalesce(lab.abnormal_lab_share, 0.0) as abnormal_lab_share,
    coalesce(dx.diagnosis_count, 0) as diagnosis_count,
    lbl.readmitted_30d
from cohort_readmission_labels lbl
left join icu_summary icu
  on icu.hadm_id = lbl.hadm_id
left join lab_summary lab
  on lab.hadm_id = lbl.hadm_id
left join diagnosis_summary dx
  on dx.hadm_id = lbl.hadm_id;
