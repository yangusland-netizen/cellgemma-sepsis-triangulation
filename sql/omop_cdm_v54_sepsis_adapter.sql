-- =============================================================================
-- Transatlantic OMOP-CDM v5.4 Unified Sepsis-3 & ATC-4 Drug Exposure Adapter View
-- Designed for AmsterdamUMCdb v1.5.0 (OMOP-CDM v5.4) & standardized OMOP ICU sites.
-- =============================================================================

CREATE OR REPLACE VIEW omop_sepsis_cohort_blinded AS
WITH adult_visits AS (
    SELECT
        vo.visit_occurrence_id AS stay_id,
        vo.person_id AS patient_id,
        EXTRACT(YEAR FROM vo.visit_start_datetime) - p.year_of_birth AS age,
        CASE WHEN p.gender_concept_id = 8507 THEN 'M' ELSE 'F' END AS sex,
        vo.visit_start_datetime AS admit_dt,
        vo.visit_end_datetime AS discharge_dt
    FROM visit_occurrence vo
    JOIN person p ON vo.person_id = p.person_id
    WHERE vo.visit_concept_id IN (9203, 262, 32037) -- ER, ER+Inpatient, Intensive Care
      AND (EXTRACT(YEAR FROM vo.visit_start_datetime) - p.year_of_birth) >= 18
),
systemic_abx AS (
    SELECT
        de.visit_occurrence_id AS stay_id,
        MIN(de.drug_exposure_start_datetime) AS first_abx_dt
    FROM drug_exposure de
    JOIN concept_ancestor ca ON de.drug_concept_id = ca.descendant_concept_id
    JOIN concept c ON ca.ancestor_concept_id = c.concept_id
    WHERE c.vocabulary_id = 'ATC'
      AND (c.concept_code LIKE 'J01%' OR c.concept_code LIKE 'J02A%')
      AND de.route_concept_id IN (4171047, 4112421, 4132161) -- IV / Oral systemic (excludes topical/SDD paste)
    GROUP BY 1
)
SELECT
    'AmsterdamUMCdb_OMOP_v54' AS cohort,
    CAST(av.stay_id AS VARCHAR) AS stay_id,
    CAST(av.patient_id AS VARCHAR) AS patient_id,
    av.age,
    av.sex,
    GREATEST(0.0, DATE_DIFF('minute', av.admit_dt, abx.first_abx_dt) / 60.0) AS t0_offset_hours,
    'OMOP_Sepsis3_Systemic_Antimicrobial_ICU' AS sepsis_qualification_type
FROM adult_visits av
JOIN systemic_abx abx
  ON av.stay_id = abx.stay_id
 AND DATE_DIFF('hour', av.admit_dt, abx.first_abx_dt) BETWEEN -24 AND 24;
