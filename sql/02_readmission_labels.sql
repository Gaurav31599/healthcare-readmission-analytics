-- Label: unplanned 30-day readmission after discharge.
-- Excludes same-day transfers and common planned/elective follow-up admissions.

drop table if exists cohort_readmission_labels;

create table cohort_readmission_labels as
with next_admissions as (
    select
        idx.subject_id,
        idx.hadm_id,
        min(next_adm.admittime) as next_admittime
    from cohort_index_admissions idx
    left join admissions next_adm
      on next_adm.subject_id = idx.subject_id
     and next_adm.hadm_id <> idx.hadm_id
     and next_adm.admittime > idx.dischtime
     and next_adm.admittime <= idx.dischtime + interval '30 days'
     and next_adm.admission_type not in ('ELECTIVE', 'NEWBORN')
    group by idx.subject_id, idx.hadm_id
)
select
    idx.*,
    nxt.next_admittime,
    case when nxt.next_admittime is not null then 1 else 0 end as readmitted_30d
from cohort_index_admissions idx
left join next_admissions nxt
  on nxt.subject_id = idx.subject_id
 and nxt.hadm_id = idx.hadm_id;

create index if not exists idx_cohort_labels_hadm
on cohort_readmission_labels(hadm_id);
