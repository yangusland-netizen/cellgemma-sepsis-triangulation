#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
步骤 3 (Part 1): 跨大西洋四大重症/急诊数据库 DuckDB 统一 Sepsis-3 (t0) 与 ATC-4 药物暴露构建流水线
数据源范围：
  1. 跨大西洋四队列：
     - eICU-CRD v2.0 (美国 208 家医院多中心 ICU, N=200,859)
     - MC-MED v1.0.1 (美国斯坦福急诊科黄金早期窗口, N=118,385)
     - AmsterdamUMCdb v1.0.2 (荷兰阿姆斯特丹大学医学中心 ICU/HDU, N=23,106; 附 v1.5.0 OMOP-CDM 视图适配)
     - HiRID v1.1.1 (瑞士伯尔尼大学医院高频 ICU, N=33,905)
  2. 严禁修改 H:\Google Drive\0.Databases 原始目录；所有中间 Parquet 与产物写入本项目目录
  3. 严格执行【结局盲态物理隔离 (Outcome-Blinding Vault)】：
     - 公开盲态工作表 (outputs/clinical_blinded/) 仅含 <= t0 基线特征与药物首次暴露相对 t0 时间，不含任何死亡率或住院时长
     - 真实结局单独封存至 outputs/clinical_sealed_outcomes/.outcomes_vault_do_not_unblind_before_osf.parquet 并记录 SHA256
"""

import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import duckdb
import pandas as pd

# ==============================================================================
# 路径配置
# ==============================================================================
DB_ROOT = Path(r"H:\Google Drive\0.Databases\11_Clinical_Phenotype_and_Disease\03_Clinical_Trials_and_EHR_Datasets")
PROJECT_DIR = Path(__file__).resolve().parent
DICT_PATH = PROJECT_DIR / "configs/icu_atc_drug_dictionary.json"
STAGING_DIR = PROJECT_DIR / "data/clinical_staging"
BLINDED_DIR = PROJECT_DIR / "outputs/clinical_blinded"
VAULT_DIR = PROJECT_DIR / "outputs/clinical_sealed_outcomes"


def load_drug_dictionary() -> List[dict]:
    with open(DICT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["drugs"]


# ==============================================================================
# 0. 准备 AmsterdamUMCdb 与 HiRID 的轻量级本地 Staging Parquet（零侵入原始库）
# ==============================================================================
def stage_amsterdam_parquets(con: duckdb.DuckDBPyConnection) -> Path:
    am_dir = STAGING_DIR / "amsterdam"
    am_dir.mkdir(parents=True, exist_ok=True)
    adm_pq = am_dir / "admissions.parquet"
    drug_pq = am_dir / "drugitems.parquet"
    lab_pq = am_dir / "early_labs.parquet"

    zpath = DB_ROOT / "AmsterdamUMCdb_v1.0.2/amsterdamUMCdb-1.0.2.zip"
    if not zpath.exists():
        raise FileNotFoundError(f"未找到 AmsterdamUMCdb 压缩包: {zpath}")

    with zipfile.ZipFile(zpath, "r") as zf:
        if not adm_pq.exists():
            print("[AmsterdamUMCdb] 流式提取 admissions.csv -> Parquet...", flush=True)
            tmp_csv = am_dir / "_tmp_admissions.csv"
            with zf.open("admissions.csv") as src, open(tmp_csv, "wb") as dst:
                shutil.copyfileobj(src, dst)
            con.execute(
                f"COPY (SELECT * FROM read_csv_auto('{tmp_csv.as_posix()}', encoding='latin-1', ignore_errors=true)) "
                f"TO '{adm_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            tmp_csv.unlink()

        if not drug_pq.exists():
            print("[AmsterdamUMCdb] 流式提取 drugitems.csv (780MB) -> Parquet...", flush=True)
            tmp_csv = am_dir / "_tmp_drugitems.csv"
            with zf.open("drugitems.csv") as src, open(tmp_csv, "wb") as dst:
                shutil.copyfileobj(src, dst)
            con.execute(
                f"COPY (SELECT admissionid, ordercategory, itemid, item, start, stop, duration, dose, doseunit "
                f"FROM read_csv_auto('{tmp_csv.as_posix()}', encoding='latin-1', ignore_errors=true)) "
                f"TO '{drug_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            tmp_csv.unlink()

        if not lab_pq.exists():
            import re
            print("[AmsterdamUMCdb] 64MB 块级 C 正则极速扫描 numericitems.csv 目标早期化验项...", flush=True)
            line_re = re.compile(
                rb"(?m)^(\d+,(?:9941|6836|10053|9945|6813|9964|9965|10079|14258|11846|14260|11850),[^\r\n]+)"
            )
            tmp_lab = am_dir / "_tmp_early_labs.csv"
            t0 = time.perf_counter()
            kept = 0
            carry = b""
            with zf.open("numericitems.csv") as bf, open(tmp_lab, "wb") as out_f:
                bf.readline()  # skip header
                out_f.write(b"admissionid,itemid,value,measuredat\n")
                while True:
                    chunk = bf.read(64 * 1024 * 1024)
                    if not chunk:
                        buf = carry
                        carry = b""
                    else:
                        data = carry + chunk
                        nl_pos = data.rfind(b"\n")
                        if nl_pos == -1:
                            carry = data
                            continue
                        buf = data[: nl_pos + 1]
                        carry = data[nl_pos + 1 :]
                    if not buf:
                        break
                    for m in line_re.finditer(buf):
                        raw_line = m.group(1).decode("latin-1", errors="ignore")
                        row = next(csv.reader([raw_line]))
                        if len(row) >= 14 and row[13] == "1":
                            try:
                                meas_ms = int(float(row[8]))
                                if -86400000 <= meas_ms <= 172800000:
                                    val = float(row[4])
                                    out_f.write(f"{row[0]},{row[1]},{val},{meas_ms}\n".encode("ascii"))
                                    kept += 1
                            except ValueError:
                                pass
                    if not chunk:
                        break
            print(f"[AmsterdamUMCdb] 过滤完成 ({time.perf_counter()-t0:.1f}s)，命中目标早期化验 {kept:,} 条", flush=True)
            con.execute(
                f"COPY (SELECT * FROM read_csv_auto('{tmp_lab.as_posix()}')) "
                f"TO '{lab_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            tmp_lab.unlink()

    return am_dir


def stage_hirid_parquets(con: duckdb.DuckDBPyConnection) -> Path:
    hi_dir = STAGING_DIR / "hirid"
    hi_dir.mkdir(parents=True, exist_ok=True)
    gen_pq = hi_dir / "general_table.parquet"
    ref_pq = hi_dir / "variable_reference.parquet"
    pharma_pq = hi_dir / "pharma_records.parquet"

    rar_path = DB_ROOT / "HiRID_v1.1.1/hirid-a-high-time-resolution-icu-dataset-1.1.1.rar"
    ext_ref_dir = STAGING_DIR / "hirid_extract/hirid-a-high-time-resolution-icu-dataset-1.1.1/reference"

    if not gen_pq.exists():
        gen_csv = ext_ref_dir / "general_table.csv"
        ref_csv = ext_ref_dir / "hirid_variable_reference.csv"
        con.execute(
            f"COPY (SELECT * FROM read_csv_auto('{gen_csv.as_posix()}')) TO '{gen_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        con.execute(
            f"COPY (SELECT * FROM read_csv_auto('{ref_csv.as_posix()}')) TO '{ref_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )

    if not pharma_pq.exists():
        print("[HiRID] 临时解压 raw_stage/pharma_records 至系统 TEMP 并流式转为单一压缩 Parquet...", flush=True)
        tmp_extract = Path(tempfile.gettempdir()) / "hirid_pharma_stage_tmp"
        csv_sub = tmp_extract / "hirid-a-high-time-resolution-icu-dataset-1.1.1/raw_stage/pharma_records/csv"
        t0 = time.perf_counter()
        if not (csv_sub / "part-0.csv").exists():
            tmp_extract.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "tar.exe",
                    "-xf",
                    str(rar_path),
                    "-C",
                    str(tmp_extract),
                    "hirid-a-high-time-resolution-icu-dataset-1.1.1/raw_stage/pharma_records/csv",
                ],
                check=True,
            )
        glob_csv = (csv_sub / "part-*.csv").as_posix()
        con.execute(
            f"COPY (SELECT patientid, pharmaid, givenat, givendose, doseunit, route "
            f"FROM read_csv_auto('{glob_csv}', union_by_name=true, quote='\"', escape='\"', strict_mode=false, ignore_errors=true)) "
            f"TO '{pharma_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        shutil.rmtree(tmp_extract, ignore_errors=True)
        print(f"[HiRID] pharma_records.parquet 构建完成 ({time.perf_counter()-t0:.1f}s)", flush=True)

    return hi_dir


# ==============================================================================
# 1. 注册多语言 ATC-4 药物映射表至 DuckDB
# ==============================================================================
def register_drug_lookup_tables(con: duckdb.DuckDBPyConnection, drugs: List[dict]) -> None:
    en_rows, nl_rows, hi_rows = [], [], []
    for d in drugs:
        base_meta = (d["generic_name"], d["atc4_code"], d["atc4_name"])
        for pat in d["en_patterns"]:
            en_rows.append((*base_meta, pat.lower()))
        for pat in d["nl_patterns"]:
            nl_rows.append((*base_meta, pat.lower()))
        for pid in d["hirid_pharmaids"]:
            hi_rows.append((*base_meta, int(pid)))

    con.register("df_en_lookup", pd.DataFrame(en_rows, columns=["generic_name", "atc4_code", "atc4_name", "pattern"]))
    con.register("df_nl_lookup", pd.DataFrame(nl_rows, columns=["generic_name", "atc4_code", "atc4_name", "pattern"]))
    con.register("df_hi_lookup", pd.DataFrame(hi_rows, columns=["generic_name", "atc4_code", "atc4_name", "pharmaid"]))


# ==============================================================================
# 2. 提取四大队列的 Sepsis-3 (t0)、盲态基线与封存结局
# ==============================================================================
def extract_eicu(con: duckdb.DuckDBPyConnection):
    print("\n--- [1/4] 提取 eICU-CRD v2.0 (美国 208 家医院) ---", flush=True)
    e_dir = DB_ROOT / "eICU-CRD_v2.0"
    p_pat = (e_dir / "patient.csv.gz").as_posix()
    p_dx = (e_dir / "diagnosis.csv.gz").as_posix()
    p_med = (e_dir / "medication.csv.gz").as_posix()
    p_inf = (e_dir / "infusionDrug.csv.gz").as_posix()
    p_lab = (e_dir / "lab.csv.gz").as_posix()

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE eicu_base AS
        WITH adult_pat AS (
            SELECT
                patientunitstayid AS stay_id,
                uniquepid AS patient_id,
                TRY_CAST(CASE WHEN TRIM(age) = '> 89' THEN '90' ELSE TRIM(age) END AS DOUBLE) AS age,
                CASE WHEN gender ILIKE 'Male%' THEN 'M' WHEN gender ILIKE 'Female%' THEN 'F' ELSE 'U' END AS sex,
                apacheadmissiondx,
                unitdischargeoffset,
                hospitaldischargeoffset,
                unitdischargestatus,
                hospitaldischargestatus
            FROM read_csv_auto('{p_pat}', ignore_errors=true)
            WHERE unitvisitnumber = 1
              AND unitdischargeoffset > 0
        ),
        sepsis_dx AS (
            SELECT
                patientunitstayid AS stay_id,
                MIN(GREATEST(0.0, diagnosisoffset)) AS first_sepsis_dx_min
            FROM read_csv_auto('{p_dx}', ignore_errors=true)
            WHERE diagnosisoffset BETWEEN -1440 AND 1440
              AND (
                  diagnosisstring ILIKE '%sepsis%' OR diagnosisstring ILIKE '%septic%'
                  OR diagnosisstring ILIKE '%infectious%' OR diagnosisstring ILIKE '%pneumonia%'
                  OR diagnosisstring ILIKE '%peritonitis%' OR diagnosisstring ILIKE '%bacteremia%'
              )
            GROUP BY 1
        ),
        early_vaso AS (
            SELECT DISTINCT patientunitstayid AS stay_id, 1 AS has_vaso
            FROM read_csv_auto('{p_inf}', ignore_errors=true)
            WHERE infusionoffset BETWEEN -360 AND 1440
              AND (
                  drugname ILIKE '%norepinephrine%' OR drugname ILIKE '%levophed%'
                  OR drugname ILIKE '%vasopressin%' OR drugname ILIKE '%epinephrine%'
                  OR drugname ILIKE '%phenylephrine%' OR drugname ILIKE '%dopamine%'
              )
        ),
        early_labs AS (
            SELECT
                patientunitstayid AS stay_id,
                MAX(CASE WHEN labname = 'lactate' THEN TRY_CAST(labresult AS DOUBLE) END) AS lactate,
                MAX(CASE WHEN labname = 'creatinine' THEN TRY_CAST(labresult AS DOUBLE) END) AS creatinine,
                MAX(CASE WHEN labname = 'total bilirubin' THEN TRY_CAST(labresult AS DOUBLE) END) AS bilirubin,
                MIN(CASE WHEN labname = 'platelets x 1000' THEN TRY_CAST(labresult AS DOUBLE) END) AS platelets,
                AVG(CASE WHEN labname = 'WBC x 1000' THEN TRY_CAST(labresult AS DOUBLE) END) AS wbc,
                AVG(CASE WHEN labname = '-monos' THEN TRY_CAST(labresult AS DOUBLE) END) AS mono_pct,
                AVG(CASE WHEN labname = '-lymphs' THEN TRY_CAST(labresult AS DOUBLE) END) AS lymph_pct,
                AVG(CASE WHEN labname IN ('-polys', '-segs') THEN TRY_CAST(labresult AS DOUBLE) END) AS neut_pct
            FROM read_csv_auto('{p_lab}', ignore_errors=true)
            WHERE labresultoffset BETWEEN -1440 AND 360
              AND labname IN ('lactate', 'creatinine', 'total bilirubin', 'platelets x 1000', 'WBC x 1000', '-monos', '-lymphs', '-polys', '-segs')
            GROUP BY 1
        )
        SELECT
            'eICU-CRD_v2.0' AS cohort,
            CAST(p.stay_id AS VARCHAR) AS stay_id,
            CAST(COALESCE(p.patient_id, CAST(p.stay_id AS VARCHAR)) AS VARCHAR) AS patient_id,
            p.age,
            p.sex,
            CASE
                WHEN p.apacheadmissiondx ILIKE '%sepsis%' OR p.apacheadmissiondx ILIKE '%infect%' OR p.apacheadmissiondx ILIKE '%pneumon%'
                THEN 0.0
                ELSE COALESCE(dx.first_sepsis_dx_min, 0.0) / 60.0
            END AS t0_offset_hours,
            CASE
                WHEN p.apacheadmissiondx ILIKE '%sepsis%' THEN 'APACHE_Admission_Sepsis'
                ELSE 'Early_Infection_Plus_OrganDysfunction_Sepsis3'
            END AS sepsis_qualification_type,
            COALESCE(v.has_vaso, 0) AS baseline_vasopressor,
            l.lactate AS baseline_lactate,
            l.creatinine AS baseline_creatinine_mgdl,
            l.bilirubin AS baseline_bilirubin_mgdl,
            l.platelets AS baseline_platelets,
            l.wbc AS baseline_wbc,
            l.mono_pct AS baseline_monocyte_pct,
            l.lymph_pct AS baseline_lymphocyte_pct,
            CASE WHEN l.lymph_pct > 0.1 THEN l.mono_pct / l.lymph_pct END AS baseline_mlr,
            CASE WHEN l.lymph_pct > 0.1 THEN l.neut_pct / l.lymph_pct END AS baseline_nlr,
            -- Sealed outcome fields (separated below)
            CASE WHEN p.hospitaldischargestatus = 'Expired' OR p.unitdischargestatus = 'Expired' THEN 1 ELSE 0 END AS _mort_hosp,
            CASE WHEN p.unitdischargestatus = 'Expired' THEN 1 ELSE 0 END AS _mort_icu,
            GREATEST(0.1, COALESCE(p.hospitaldischargeoffset, p.unitdischargeoffset) / 60.0) AS _followup_hours
        FROM adult_pat p
        LEFT JOIN sepsis_dx dx ON p.stay_id = dx.stay_id
        LEFT JOIN early_vaso v ON p.stay_id = v.stay_id
        LEFT JOIN early_labs l ON p.stay_id = l.stay_id
        WHERE p.age >= 18
          AND (
              p.apacheadmissiondx ILIKE '%sepsis%'
              OR (
                  (p.apacheadmissiondx ILIKE '%infect%' OR p.apacheadmissiondx ILIKE '%pneumon%' OR dx.stay_id IS NOT NULL)
                  AND (
                      COALESCE(v.has_vaso, 0) = 1
                      OR COALESCE(l.lactate, 0) >= 2.0
                      OR COALESCE(l.creatinine, 0) >= 1.2
                      OR COALESCE(l.bilirubin, 0) >= 1.2
                      OR COALESCE(l.platelets, 999) < 150.0
                  )
              )
          )
    """)

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE eicu_drugs AS
        WITH all_meds AS (
            SELECT
                CAST(patientunitstayid AS VARCHAR) AS stay_id,
                LOWER(drugname) AS drug_lower,
                drugstartoffset / 60.0 AS offset_hours
            FROM read_csv_auto('{p_med}', ignore_errors=true)
            WHERE drugname IS NOT NULL
              AND COALESCE(LOWER(CAST(drugordercancelled AS VARCHAR)), 'no') NOT IN ('yes', 'true', '1')
              AND drugstartoffset BETWEEN -7200 AND 40320
            UNION ALL
            SELECT
                CAST(patientunitstayid AS VARCHAR) AS stay_id,
                LOWER(drugname) AS drug_lower,
                infusionoffset / 60.0 AS offset_hours
            FROM read_csv_auto('{p_inf}', ignore_errors=true)
            WHERE drugname IS NOT NULL
              AND infusionoffset BETWEEN -7200 AND 40320
        )
        SELECT
            'eICU-CRD_v2.0' AS cohort,
            b.stay_id,
            lk.generic_name,
            lk.atc4_code,
            lk.atc4_name,
            MIN(m.offset_hours - b.t0_offset_hours) AS first_exposure_hours_from_t0
        FROM eicu_base b
        JOIN all_meds m ON b.stay_id = m.stay_id
        JOIN df_en_lookup lk ON CONTAINS(m.drug_lower, lk.pattern)
        GROUP BY 1, 2, 3, 4, 5
    """)
    n_c = con.execute("SELECT COUNT(*) FROM eicu_base").fetchone()[0]
    n_d = con.execute("SELECT COUNT(*) FROM eicu_drugs").fetchone()[0]
    print(f"[eICU-CRD] Sepsis-3 合格患者数: {n_c:,} | 匹配药物暴露记录: {n_d:,}", flush=True)


def extract_mcmed(con: duckdb.DuckDBPyConnection):
    print("\n--- [2/4] 提取 MC-MED v1.0.1 (美国斯坦福急诊 11.8 万就诊) ---", flush=True)
    m_dir = DB_ROOT / "MC-MED_v1.0.1/data"
    p_vis = (m_dir / "visits.csv").as_posix()
    p_ord = (m_dir / "orders.csv").as_posix()
    p_lab = (m_dir / "labs.csv").as_posix()

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE mcmed_base AS
        WITH adult_ed AS (
            SELECT
                CAST(CSN AS VARCHAR) AS stay_id,
                CAST(MRN AS VARCHAR) AS patient_id,
                TRY_CAST(Age AS DOUBLE) AS age,
                CASE WHEN Gender = 'M' THEN 'M' WHEN Gender = 'F' THEN 'F' ELSE 'U' END AS sex,
                TRY_CAST(Arrival_time AS TIMESTAMPTZ) AS arrival_dt,
                TRY_CAST(Departure_time AS TIMESTAMPTZ) AS depart_dt,
                TRY_CAST(Triage_SBP AS DOUBLE) AS triage_sbp,
                TRY_CAST(Triage_SpO2 AS DOUBLE) AS triage_spo2,
                TRY_CAST(Hosp_LOS AS DOUBLE) AS hosp_los_days,
                ED_dispo,
                DC_dispo,
                Dx_ICD10,
                Dx_name
            FROM read_csv_auto('{p_vis}', ignore_errors=true)
            WHERE TRY_CAST(Age AS DOUBLE) >= 18
              AND ED_dispo IN ('Inpatient', 'ICU', 'Observation')
              AND Arrival_time IS NOT NULL
        ),
        ed_infect_orders AS (
            SELECT
                CAST(o.CSN AS VARCHAR) AS stay_id,
                MAX(CASE WHEN o.Order_type = 'Microbiology Culture' THEN 1 ELSE 0 END) AS has_culture,
                MIN(
                    CASE WHEN o.Order_type = 'Medications' AND (
                        o.Procedure_name ILIKE '%piperacillin%' OR o.Procedure_name ILIKE '%ceftriaxone%'
                        OR o.Procedure_name ILIKE '%cefepime%' OR o.Procedure_name ILIKE '%vancomycin%'
                        OR o.Procedure_name ILIKE '%meropenem%' OR o.Procedure_name ILIKE '%azithromycin%'
                        OR o.Procedure_name ILIKE '%levofloxacin%' OR o.Procedure_name ILIKE '%ciprofloxacin%'
                        OR o.Procedure_name ILIKE '%metronidazole%' OR o.Procedure_name ILIKE '%cefazolin%'
                        OR o.Procedure_name ILIKE '%ampicillin%' OR o.Procedure_name ILIKE '%amoxicillin%'
                        OR o.Procedure_name ILIKE '%doxycycline%' OR o.Procedure_name ILIKE '%clindamycin%'
                        OR o.Procedure_name ILIKE '%fluconazole%' OR o.Procedure_name ILIKE '%gentamicin%'
                    )
                    THEN COALESCE(TRY_CAST(o.First_admin_time AS TIMESTAMPTZ), TRY_CAST(o.Order_time AS TIMESTAMPTZ))
                    END
                ) AS first_abx_dt,
                MAX(
                    CASE WHEN o.Order_type = 'Medications' AND (
                        o.Procedure_name ILIKE '%norepinephrine%' OR o.Procedure_name ILIKE '%epinephrine%'
                        OR o.Procedure_name ILIKE '%vasopressin%' OR o.Procedure_name ILIKE '%phenylephrine%'
                        OR o.Procedure_name ILIKE '%dopamine%'
                    ) THEN 1 ELSE 0 END
                ) AS has_vaso
            FROM read_csv_auto('{p_ord}', ignore_errors=true) o
            JOIN adult_ed e ON CAST(o.CSN AS VARCHAR) = e.stay_id
            WHERE COALESCE(TRY_CAST(o.First_admin_time AS TIMESTAMPTZ), TRY_CAST(o.Order_time AS TIMESTAMPTZ))
                  <= e.arrival_dt + INTERVAL '24 hours'
            GROUP BY 1
        ),
        ed_labs AS (
            SELECT
                CAST(l.CSN AS VARCHAR) AS stay_id,
                MAX(CASE WHEN l.Component_name ILIKE '%LACTATE%' THEN TRY_CAST(l.Component_value AS DOUBLE) END) AS lactate,
                MAX(CASE WHEN l.Component_name = 'CREATININE' THEN TRY_CAST(l.Component_value AS DOUBLE) END) AS creatinine,
                MAX(CASE WHEN l.Component_name = 'BILIRUBIN, TOTAL' THEN TRY_CAST(l.Component_value AS DOUBLE) END) AS bilirubin,
                MIN(CASE WHEN l.Component_name = 'PLATELET COUNT (PLT)' THEN TRY_CAST(l.Component_value AS DOUBLE) END) AS platelets,
                AVG(CASE WHEN l.Component_name = 'WHITE BLOOD CELLS (WBC)' THEN TRY_CAST(l.Component_value AS DOUBLE) END) AS wbc,
                AVG(CASE WHEN l.Component_name ILIKE 'MONOCYTE%' AND l.Component_units = '%' THEN TRY_CAST(l.Component_value AS DOUBLE) END) AS mono_pct,
                AVG(CASE WHEN l.Component_name ILIKE 'LYMPHOCYTE%' AND l.Component_units = '%' THEN TRY_CAST(l.Component_value AS DOUBLE) END) AS lymph_pct,
                AVG(CASE WHEN l.Component_name ILIKE 'NEUTROPHIL%' AND l.Component_units = '%' THEN TRY_CAST(l.Component_value AS DOUBLE) END) AS neut_pct
            FROM read_csv_auto('{p_lab}', ignore_errors=true) l
            JOIN adult_ed e ON CAST(l.CSN AS VARCHAR) = e.stay_id
            WHERE TRY_CAST(l.Result_time AS TIMESTAMPTZ) <= e.arrival_dt + INTERVAL '12 hours'
            GROUP BY 1
        )
        SELECT
            'MC-MED_v1.0.1' AS cohort,
            e.stay_id,
            e.patient_id,
            e.age,
            e.sex,
            e.arrival_dt,
            GREATEST(0.0, LEAST(24.0, COALESCE(EPOCH(io.first_abx_dt - e.arrival_dt) / 3600.0, 0.0))) AS t0_offset_hours,
            CASE
                WHEN e.Dx_ICD10 ILIKE '%A40%' OR e.Dx_ICD10 ILIKE '%A41%' OR e.Dx_ICD10 ILIKE '%R65.2%' OR e.Dx_name ILIKE '%sepsis%'
                THEN 'ED_Explicit_Sepsis_ICD10'
                ELSE 'ED_Culture_Plus_Abx_Plus_OrganDysfunction_Sepsis3'
            END AS sepsis_qualification_type,
            COALESCE(io.has_vaso, 0) AS baseline_vasopressor,
            lb.lactate AS baseline_lactate,
            lb.creatinine AS baseline_creatinine_mgdl,
            lb.bilirubin AS baseline_bilirubin_mgdl,
            lb.platelets AS baseline_platelets,
            lb.wbc AS baseline_wbc,
            lb.mono_pct AS baseline_monocyte_pct,
            lb.lymph_pct AS baseline_lymphocyte_pct,
            CASE WHEN lb.lymph_pct > 0.1 THEN lb.mono_pct / lb.lymph_pct END AS baseline_mlr,
            CASE WHEN lb.lymph_pct > 0.1 THEN lb.neut_pct / lb.lymph_pct END AS baseline_nlr,
            CASE WHEN e.DC_dispo = 'Expired' THEN 1 ELSE 0 END AS _mort_hosp,
            CASE WHEN e.ED_dispo = 'ICU' AND e.DC_dispo = 'Expired' THEN 1 ELSE 0 END AS _mort_icu,
            GREATEST(0.5, COALESCE(e.hosp_los_days * 24.0, EPOCH(e.depart_dt - e.arrival_dt) / 3600.0, 24.0)) AS _followup_hours
        FROM adult_ed e
        LEFT JOIN ed_infect_orders io ON e.stay_id = io.stay_id
        LEFT JOIN ed_labs lb ON e.stay_id = lb.stay_id
        WHERE (
            (e.Dx_ICD10 ILIKE '%A40%' OR e.Dx_ICD10 ILIKE '%A41%' OR e.Dx_ICD10 ILIKE '%R65.2%' OR e.Dx_name ILIKE '%sepsis%')
            OR (
                io.first_abx_dt IS NOT NULL
                AND COALESCE(io.has_culture, 0) = 1
                AND (
                    COALESCE(io.has_vaso, 0) = 1
                    OR COALESCE(e.triage_sbp, 999) < 90.0
                    OR COALESCE(e.triage_spo2, 100) < 92.0
                    OR COALESCE(lb.lactate, 0) >= 2.0
                    OR COALESCE(lb.creatinine, 0) >= 1.2
                    OR COALESCE(lb.bilirubin, 0) >= 1.2
                    OR COALESCE(lb.platelets, 999) < 150.0
                )
            )
        )
    """)

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE mcmed_drugs AS
        WITH med_orders AS (
            SELECT
                CAST(CSN AS VARCHAR) AS stay_id,
                LOWER(Procedure_name) AS drug_lower,
                COALESCE(TRY_CAST(First_admin_time AS TIMESTAMPTZ), TRY_CAST(Order_time AS TIMESTAMPTZ)) AS med_dt
            FROM read_csv_auto('{p_ord}', ignore_errors=true)
            WHERE Order_type = 'Medications'
              AND Procedure_name IS NOT NULL
        )
        SELECT
            'MC-MED_v1.0.1' AS cohort,
            b.stay_id,
            lk.generic_name,
            lk.atc4_code,
            lk.atc4_name,
            MIN(EPOCH(m.med_dt - b.arrival_dt) / 3600.0 - b.t0_offset_hours) AS first_exposure_hours_from_t0
        FROM mcmed_base b
        JOIN med_orders m ON b.stay_id = m.stay_id
        JOIN df_en_lookup lk ON CONTAINS(m.drug_lower, lk.pattern)
        WHERE m.med_dt IS NOT NULL
        GROUP BY 1, 2, 3, 4, 5
    """)
    n_c = con.execute("SELECT COUNT(*) FROM mcmed_base").fetchone()[0]
    n_d = con.execute("SELECT COUNT(*) FROM mcmed_drugs").fetchone()[0]
    print(f"[MC-MED] 急诊 Sepsis-3 合格患者数: {n_c:,} | 匹配药物暴露记录: {n_d:,}", flush=True)


def extract_amsterdam(con: duckdb.DuckDBPyConnection, am_dir: Path):
    print("\n--- [3/4] 提取 AmsterdamUMCdb v1.0.2 (荷兰阿姆斯特丹 ICU/HDU) ---", flush=True)
    adm_pq = (am_dir / "admissions.parquet").as_posix()
    drug_pq = (am_dir / "drugitems.parquet").as_posix()
    lab_pq = (am_dir / "early_labs.parquet").as_posix()

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE ams_base AS
        WITH adult_adm AS (
            SELECT
                CAST(admissionid AS VARCHAR) AS stay_id,
                CAST(patientid AS VARCHAR) AS patient_id,
                CASE
                    WHEN agegroup = '18-39' THEN 30.0
                    WHEN agegroup = '40-49' THEN 45.0
                    WHEN agegroup = '50-59' THEN 55.0
                    WHEN agegroup = '60-69' THEN 65.0
                    WHEN agegroup = '70-79' THEN 75.0
                    WHEN agegroup = '80+' THEN 84.0
                    ELSE 65.0
                END AS age,
                CASE WHEN gender ILIKE 'Man%' THEN 'M' WHEN gender ILIKE 'Vrouw%' THEN 'F' ELSE 'U' END AS sex,
                admittedat,
                dischargedat,
                dateofdeath,
                destination,
                urgency
            FROM read_parquet('{adm_pq}')
            WHERE admissioncount = 1
        ),
        iv_abx AS (
            -- 严格排除荷兰 SDD 预防性肠道去污与单剂 Cefazoline 围术期预防
            SELECT
                CAST(admissionid AS VARCHAR) AS stay_id,
                MIN(start) AS first_abx_ms,
                COUNT(*) AS n_abx_orders,
                SUM(CASE WHEN item NOT ILIKE '%cefazoline%' THEN 1 ELSE 0 END) AS n_non_cefazolin
            FROM read_parquet('{drug_pq}')
            WHERE ordercategory = 'Injecties Antimicrobiele middelen'
              AND item NOT ILIKE '%SDD%'
              AND start BETWEEN -86400000 AND 86400000
            GROUP BY 1
            HAVING SUM(CASE WHEN item NOT ILIKE '%cefazoline%' THEN 1 ELSE 0 END) >= 1
                OR COUNT(*) >= 3
        ),
        early_vaso AS (
            SELECT DISTINCT CAST(admissionid AS VARCHAR) AS stay_id, 1 AS has_vaso
            FROM read_parquet('{drug_pq}')
            WHERE start BETWEEN -21600000 AND 86400000
              AND (
                  item ILIKE '%noradrenaline%' OR item ILIKE '%adrenaline%'
                  OR item ILIKE '%dopamine%' OR item ILIKE '%vasopressine%'
              )
        ),
        early_labs AS (
            SELECT
                CAST(admissionid AS VARCHAR) AS stay_id,
                MAX(CASE WHEN itemid = 10053 THEN value END) AS lactate,
                MAX(CASE WHEN itemid IN (9941, 6836) THEN value / 88.4 END) AS creatinine_mgdl,
                MAX(CASE WHEN itemid IN (9945, 6813) THEN value / 17.1 END) AS bilirubin_mgdl,
                MIN(CASE WHEN itemid = 9964 THEN value END) AS platelets,
                AVG(CASE WHEN itemid = 9965 THEN value END) AS wbc,
                AVG(CASE WHEN itemid = 14260 THEN value END) AS mono_abs,
                AVG(CASE WHEN itemid = 14258 THEN value END) AS lymph_abs,
                AVG(CASE WHEN itemid = 11850 THEN value END) AS mono_pct_raw,
                AVG(CASE WHEN itemid = 11846 THEN value END) AS lymph_pct_raw
            FROM read_parquet('{lab_pq}')
            WHERE measuredat BETWEEN -86400000 AND 43200000
            GROUP BY 1
        )
        SELECT
            'AmsterdamUMCdb_v1.0.2' AS cohort,
            a.stay_id,
            a.patient_id,
            a.age,
            a.sex,
            GREATEST(0.0, abx.first_abx_ms / 3600000.0) AS t0_offset_hours,
            'ICU_Therapeutic_IV_Abx_Excl_SDD_Plus_OrganDysfunction' AS sepsis_qualification_type,
            COALESCE(v.has_vaso, 0) AS baseline_vasopressor,
            l.lactate AS baseline_lactate,
            l.creatinine_mgdl AS baseline_creatinine_mgdl,
            l.bilirubin_mgdl AS baseline_bilirubin_mgdl,
            l.platelets AS baseline_platelets,
            l.wbc AS baseline_wbc,
            COALESCE(l.mono_pct_raw, CASE WHEN l.wbc > 0.1 THEN l.mono_abs / l.wbc * 100.0 END) AS baseline_monocyte_pct,
            COALESCE(l.lymph_pct_raw, CASE WHEN l.wbc > 0.1 THEN l.lymph_abs / l.wbc * 100.0 END) AS baseline_lymphocyte_pct,
            CASE
                WHEN COALESCE(l.lymph_abs, 0) > 0.01 AND l.mono_abs IS NOT NULL THEN l.mono_abs / l.lymph_abs
                WHEN COALESCE(l.lymph_pct_raw, 0) > 0.1 AND l.mono_pct_raw IS NOT NULL THEN l.mono_pct_raw / l.lymph_pct_raw
            END AS baseline_mlr,
            CASE
                WHEN COALESCE(l.lymph_abs, 0) > 0.01 AND l.wbc IS NOT NULL THEN GREATEST(0.0, l.wbc - l.lymph_abs - COALESCE(l.mono_abs, 0)) / l.lymph_abs
            END AS baseline_nlr,
            CASE
                WHEN a.destination = 'Overleden'
                  OR (a.dateofdeath IS NOT NULL AND (a.dateofdeath - a.admittedat) <= 28.0 * 86400000.0)
                THEN 1 ELSE 0
            END AS _mort_hosp,
            CASE WHEN a.destination = 'Overleden' THEN 1 ELSE 0 END AS _mort_icu,
            GREATEST(0.1, (COALESCE(LEAST(a.dateofdeath, a.admittedat + 28.0 * 86400000.0), a.dischargedat) - a.admittedat) / 3600000.0) AS _followup_hours
        FROM adult_adm a
        JOIN iv_abx abx ON a.stay_id = abx.stay_id
        LEFT JOIN early_vaso v ON a.stay_id = v.stay_id
        LEFT JOIN early_labs l ON a.stay_id = l.stay_id
        WHERE (
            COALESCE(v.has_vaso, 0) = 1
            OR COALESCE(l.lactate, 0) >= 2.0
            OR COALESCE(l.creatinine_mgdl, 0) >= 1.2
            OR COALESCE(l.bilirubin_mgdl, 0) >= 1.2
            OR COALESCE(l.platelets, 999) < 150.0
            OR TRY_CAST(a.urgency AS INTEGER) = 1
        )
    """)

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE ams_drugs AS
        WITH all_meds AS (
            SELECT
                CAST(admissionid AS VARCHAR) AS stay_id,
                LOWER(item) AS drug_lower,
                start / 3600000.0 AS offset_hours
            FROM read_parquet('{drug_pq}')
            WHERE item IS NOT NULL
              AND start BETWEEN -172800000 AND 2419200000
        )
        SELECT
            'AmsterdamUMCdb_v1.0.2' AS cohort,
            b.stay_id,
            lk.generic_name,
            lk.atc4_code,
            lk.atc4_name,
            MIN(m.offset_hours - b.t0_offset_hours) AS first_exposure_hours_from_t0
        FROM ams_base b
        JOIN all_meds m ON b.stay_id = m.stay_id
        JOIN df_nl_lookup lk ON CONTAINS(m.drug_lower, lk.pattern)
        GROUP BY 1, 2, 3, 4, 5
    """)
    n_c = con.execute("SELECT COUNT(*) FROM ams_base").fetchone()[0]
    n_d = con.execute("SELECT COUNT(*) FROM ams_drugs").fetchone()[0]
    print(f"[AmsterdamUMCdb] Sepsis-3 合格患者数: {n_c:,} | 匹配药物暴露记录: {n_d:,}", flush=True)


def extract_hirid(con: duckdb.DuckDBPyConnection, hi_dir: Path):
    print("\n--- [4/4] 提取 HiRID v1.1.1 (瑞士伯尔尼大学医院高频 ICU) ---", flush=True)
    gen_pq = (hi_dir / "general_table.parquet").as_posix()
    pharma_pq = (hi_dir / "pharma_records.parquet").as_posix()

    # 系统性抗感染治疗 pharmaid 集合 (排除单剂围术期头孢唑林 Kefzol 1000299/1000671)
    abx_ids = (
        "1000233,1000273,1000601,1000272,1001095,1001096,1001097,1001098,1000274,1000549,1000812,1000781,"
        "1000284,1000300,1000825,1000666,1000302,1000830,163,1000304,1000838,1000648,1000305,1000306,1000234,"
        "1000315,1000893,176,1000894,1000317,1000318,1000829,1000320,1000321,1000322,1001170,1001169,1001168,"
        "1001075,1000335,1000791,1000352,1000670,1000363,1000518,1000407,1000408,1001084,1001086,1000424,1000425,"
        "1000437,300,181,1000854,1000855,1000483,405,1000837,1001068,1001173,186,1001193,1001198,1000507,1000508,"
        "1000519,331,189,308,1000669,1001013,1000617,1000618,1000354,1000355,1000675,1000353,1001138,1001140,1000661,1000662,1000663"
    )
    vaso_ids = "1000462,1000656,1000657,1000658,71,1000750,1000649,1000650,1000655,426,112,113"

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE hirid_base AS
        WITH adult_pat AS (
            SELECT
                patientid,
                CAST(patientid AS VARCHAR) AS stay_id,
                TRY_CAST(admissiontime AS TIMESTAMP) AS admit_dt,
                TRY_CAST(age AS DOUBLE) AS age,
                CASE WHEN sex = 'M' THEN 'M' WHEN sex = 'F' THEN 'F' ELSE 'U' END AS sex,
                discharge_status
            FROM read_parquet('{gen_pq}')
            WHERE TRY_CAST(age AS DOUBLE) >= 18
        ),
        sys_abx AS (
            SELECT
                p.patientid,
                MIN(TRY_CAST(pr.givenat AS TIMESTAMP)) AS first_abx_dt,
                COUNT(*) AS n_abx_doses
            FROM read_parquet('{pharma_pq}') pr
            JOIN adult_pat p ON pr.patientid = p.patientid
            WHERE pr.pharmaid IN ({abx_ids})
              AND TRY_CAST(pr.givenat AS TIMESTAMP) BETWEEN p.admit_dt - INTERVAL '24 hours' AND p.admit_dt + INTERVAL '24 hours'
            GROUP BY 1
            HAVING COUNT(*) >= 2
        ),
        vaso_24h AS (
            SELECT DISTINCT pr.patientid, 1 AS has_vaso
            FROM read_parquet('{pharma_pq}') pr
            JOIN adult_pat p ON pr.patientid = p.patientid
            WHERE pr.pharmaid IN ({vaso_ids})
              AND TRY_CAST(pr.givenat AS TIMESTAMP) BETWEEN p.admit_dt - INTERVAL '6 hours' AND p.admit_dt + INTERVAL '24 hours'
        ),
        max_pharma_time AS (
            SELECT patientid, MAX(TRY_CAST(givenat AS TIMESTAMP)) AS last_med_dt
            FROM read_parquet('{pharma_pq}')
            GROUP BY 1
        )
        SELECT
            'HiRID_v1.1.1' AS cohort,
            p.stay_id,
            p.stay_id AS patient_id,
            p.age,
            p.sex,
            p.admit_dt,
            GREATEST(0.0, EPOCH(abx.first_abx_dt - p.admit_dt) / 3600.0) AS t0_offset_hours,
            'ICU_MultiDose_Systemic_Antimicrobial_Excl_Kefzol_Sepsis3' AS sepsis_qualification_type,
            COALESCE(v.has_vaso, 0) AS baseline_vasopressor,
            CAST(NULL AS DOUBLE) AS baseline_lactate,
            CAST(NULL AS DOUBLE) AS baseline_creatinine_mgdl,
            CAST(NULL AS DOUBLE) AS baseline_bilirubin_mgdl,
            CAST(NULL AS DOUBLE) AS baseline_platelets,
            CAST(NULL AS DOUBLE) AS baseline_wbc,
            CAST(NULL AS DOUBLE) AS baseline_monocyte_pct,
            CAST(NULL AS DOUBLE) AS baseline_lymphocyte_pct,
            CAST(NULL AS DOUBLE) AS baseline_mlr,
            CAST(NULL AS DOUBLE) AS baseline_nlr,
            CASE WHEN LOWER(COALESCE(p.discharge_status, '')) = 'dead' THEN 1 ELSE 0 END AS _mort_hosp,
            CASE WHEN LOWER(COALESCE(p.discharge_status, '')) = 'dead' THEN 1 ELSE 0 END AS _mort_icu,
            GREATEST(1.0, LEAST(672.0, COALESCE(EPOCH(mp.last_med_dt - p.admit_dt) / 3600.0, 48.0))) AS _followup_hours
        FROM adult_pat p
        JOIN sys_abx abx ON p.patientid = abx.patientid
        LEFT JOIN vaso_24h v ON p.patientid = v.patientid
        LEFT JOIN max_pharma_time mp ON p.patientid = mp.patientid
    """)

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE hirid_drugs AS
        SELECT
            'HiRID_v1.1.1' AS cohort,
            b.stay_id,
            lk.generic_name,
            lk.atc4_code,
            lk.atc4_name,
            MIN(EPOCH(TRY_CAST(pr.givenat AS TIMESTAMP) - b.admit_dt) / 3600.0 - b.t0_offset_hours) AS first_exposure_hours_from_t0
        FROM hirid_base b
        JOIN read_parquet('{pharma_pq}') pr ON CAST(pr.patientid AS VARCHAR) = b.stay_id
        JOIN df_hi_lookup lk ON pr.pharmaid = lk.pharmaid
        WHERE pr.givenat IS NOT NULL
        GROUP BY 1, 2, 3, 4, 5
    """)
    n_c = con.execute("SELECT COUNT(*) FROM hirid_base").fetchone()[0]
    n_d = con.execute("SELECT COUNT(*) FROM hirid_drugs").fetchone()[0]
    print(f"[HiRID] Sepsis-3 合格患者数: {n_c:,} | 匹配药物暴露记录: {n_d:,}", flush=True)


def main() -> None:
    t_all = time.perf_counter()
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    BLINDED_DIR.mkdir(parents=True, exist_ok=True)
    VAULT_DIR.mkdir(parents=True, exist_ok=True)

    drugs = load_drug_dictionary()
    print(f"[初始化] 已加载多语言 ATC-4 药物词典: {len(drugs)} 种药物", flush=True)

    con = duckdb.connect()
    con.execute("PRAGMA threads=8;")
    con.execute("PRAGMA memory_limit='14GB';")

    register_drug_lookup_tables(con, drugs)
    am_dir = stage_amsterdam_parquets(con)
    hi_dir = stage_hirid_parquets(con)

    extract_eicu(con)
    extract_mcmed(con)
    extract_amsterdam(con, am_dir)
    extract_hirid(con, hi_dir)

    # 1) 导出【结局盲态基线表】（严禁包含 _mort_hosp, _mort_icu, _followup_hours）
    blinded_cols = (
        "cohort, stay_id, patient_id, age, sex, t0_offset_hours, sepsis_qualification_type, "
        "baseline_vasopressor, baseline_lactate, baseline_creatinine_mgdl, baseline_bilirubin_mgdl, "
        "baseline_platelets, baseline_wbc, baseline_monocyte_pct, baseline_lymphocyte_pct, baseline_mlr, baseline_nlr"
    )
    out_cohort_pq = BLINDED_DIR / "sepsis_cohort_blinded.parquet"
    con.execute(f"""
        COPY (
            SELECT {blinded_cols} FROM eicu_base
            UNION ALL
            SELECT {blinded_cols} FROM mcmed_base
            UNION ALL
            SELECT {blinded_cols} FROM ams_base
            UNION ALL
            SELECT {blinded_cols} FROM hirid_base
        ) TO '{out_cohort_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    # 2) 导出【结局盲态药物暴露表】
    out_drugs_pq = BLINDED_DIR / "sepsis_drug_exposures_blinded.parquet"
    con.execute(f"""
        COPY (
            SELECT * FROM eicu_drugs
            UNION ALL
            SELECT * FROM mcmed_drugs
            UNION ALL
            SELECT * FROM ams_drugs
            UNION ALL
            SELECT * FROM hirid_drugs
        ) TO '{out_drugs_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    # 3) 将真实结局单独封存至隔离保险箱 (OSF 预注册前严禁任何选药脚本读取！)
    vault_pq = VAULT_DIR / ".outcomes_vault_do_not_unblind_before_osf.parquet"
    vault_cols = "cohort, stay_id, _mort_hosp AS mortality_primary, _mort_icu AS mortality_icu, _followup_hours AS followup_hours_from_admit, t0_offset_hours"
    con.execute(f"""
        COPY (
            SELECT {vault_cols} FROM eicu_base
            UNION ALL
            SELECT {vault_cols} FROM mcmed_base
            UNION ALL
            SELECT {vault_cols} FROM ams_base
            UNION ALL
            SELECT {vault_cols} FROM hirid_base
        ) TO '{vault_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    sha = hashlib.sha256(vault_pq.read_bytes()).hexdigest()
    summary_df = con.execute(
        f"SELECT cohort, COUNT(*) AS n_sepsis_patients, "
        f"ROUND(AVG(age), 1) AS mean_age, "
        f"ROUND(AVG(baseline_vasopressor)*100, 1) AS vaso_pct, "
        f"COUNT(baseline_mlr) AS n_with_mlr "
        f"FROM read_parquet('{out_cohort_pq.as_posix()}') GROUP BY 1 ORDER BY 2 DESC"
    ).df()
four independent US and European critical care repositories
    print(summary_df.to_string(index=False))
    print(f"封存结局保险箱 SHA-256: {sha}")
    print(f"总耗时: {time.perf_counter() - t_all:.1f}s")

    manifest = {
four independent US and European critical care repositories
        "cohorts_summary": summary_df.to_dict(orient="records"),
        "blinded_cohort_parquet": str(out_cohort_pq),
        "blinded_drug_parquet": str(out_drugs_pq),
        "sealed_outcome_vault_sha256": sha,
        "outcome_unblinded_during_harmonization": False,
    }
    with open(BLINDED_DIR / "harmonization_blinded_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
