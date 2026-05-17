-- Cohort: adult index admissions with enough information to evaluate 30-day readmission.
-- Dialect: PostgreSQL-compatible MIMIC-III schema.
-- Important: run only in an approved MIMIC-III environment.

drop table if exists cohort_index_admissions;

create table cohort_index_admissions as
select
    adm.subject_id,
    adm.hadm_id,
    adm.admittime,
    adm.dischtime,
    adm.admission_type,
    adm.admission_location,
    adm.discharge_location,
    pat.gender,
    extract(year from age(adm.admittime, pat.dob))::int as age_at_admit,
    row_number() over (
        partition by adm.subject_id
        order by adm.admittime, adm.hadm_id
    ) as patient_admission_number
from admissions adm
join patients pat
  on pat.subject_id = adm.subject_id
where extract(year from age(adm.admittime, pat.dob)) >= 18
  and adm.dischtime is not null
  and adm.hospital_expire_flag = 0
  and adm.admission_type not in ('NEWBORN')
  and adm.discharge_location not ilike '%DEAD%';

create index if not exists idx_cohort_index_subject_time
on cohort_index_admissions(subject_id, admittime, dischtime);
