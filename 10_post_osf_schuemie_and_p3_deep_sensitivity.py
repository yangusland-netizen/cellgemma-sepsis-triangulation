#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Post-OSF (https://osf.io/5vxft) Exploratory & Sensitivity Supplement Suite:
严格遵守开放科学预注册边界：所有结果均标记为 `POST_OSF_EXPLORATORY_SUPPLEMENT_TO_5VXFT`，
独立输出至 `outputs/post_osf_supplement/`，绝不覆盖预注册主结果表 `UNBLINDED_OSF_MASTER_RESULTS.*`。

包含三大核心验证模块：
  1. Schuemie 经验零分布校准 (Schuemie et al., Stat Med 2014 / PNAS 2018):
     - (1A) 全部 3 项预设阴性对照 (NC1+NC2+NC3) 高斯随机效应系统误差零分布校准
     - (1B) 剔除姑息吗啡混杂后的干净阴性对照 (NC2+NC3) 零分布校准
     - (1C) 零均值保守方差膨胀校准 (Conservative Zero-Mean Variance-Inflation Null: mu_null=0, 绝不借用正向偏倚均值放大保护效应!)
  2. P3 (Propofol vs. Midazolam, N01AX_SED) 六维深度临床亚组与混杂剥离压力测试:
     - S-P3.1: 确诊有创机械通气 / 持续镇静泵注亚组 (剔除短时操作/单次插管诱导推注)
     - S-P3.2: 纯非择期急诊重症入科亚组 (剔除 AmsterdamUMCdb 择期手术与 eICU 手术室转入患者，击穿围术期快通道拔管混杂)
     - S-P3.3: 血流动力学脓毒性休克分层 (Septic Shock [Vasopressor=1] vs. Non-Shock Sepsis [Vasopressor=0])
     - S-P3.4: 感染解剖来源分层 (Pulmonary/Pneumonia Sepsis vs. Non-Pulmonary Sepsis)
     - S-P3.5: Propofol 首 24h 剂量强度反应关系 (Low-to-Moderate Dose vs. High Dose Propofol vs. Midazolam)
     - S-P3.6: 镇静类三药闭合因果三角与 NEJM MENDS2 RCT 对齐检验 (Dexmedetomidine vs. Midazolam & Propofol vs. Dexmedetomidine)
  3. 微观-宏观连续 ΔPRS vs. Clinical log(HR) 校准诊断 (OSF Other Planned Analysis #2)
"""

import json
import math
import warnings
from importlib import import_module
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, pearsonr, spearmanr

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent
DB_ROOT = Path(r"H:\Google Drive\0.Databases\11_Clinical_Phenotype_and_Disease\03_Clinical_Trials_and_EHR_Datasets")
STAGING_DIR = PROJECT_DIR / "data/clinical_staging"
BLINDED_DIR = PROJECT_DIR / "outputs/clinical_blinded"
VAULT_PATH = PROJECT_DIR / "outputs/clinical_sealed_outcomes/.outcomes_vault_do_not_unblind_before_osf.parquet"
MASTER_JSON = PROJECT_DIR / "outputs/tte_results/UNBLINDED_OSF_MASTER_RESULTS.json"
SUPP_OUT_DIR = PROJECT_DIR / "outputs/post_osf_supplement"


# ==============================================================================
# 模块 1: Schuemie (Stat Med 2014) 经验零分布拟合与 p 值校准
# ==============================================================================
def fit_empirical_null_mle(log_hrs: List[float], ses: List[float], fix_zero_mean: bool = False) -> Tuple[float, float]:
    """最大化边际高斯对数似然拟合系统误差分布 theta_null ~ N(mu_null, sigma_null^2)"""
    y = np.array(log_hrs, dtype=np.float64)
    s2 = np.array(ses, dtype=np.float64) ** 2

    if fix_zero_mean:
        def nll_zero(params):
            sig2 = math.exp(params[0])
            v = sig2 + s2
            return 0.5 * float(np.sum(np.log(2.0 * math.pi * v) + (y ** 2) / v))

        res = minimize(nll_zero, x0=[math.log(0.02)], method="BFGS")
        return 0.0, float(math.sqrt(math.exp(res.x[0])))

    def nll(params):
        mu = params[0]
        sig2 = math.exp(params[1])
        v = sig2 + s2
        return 0.5 * float(np.sum(np.log(2.0 * math.pi * v) + ((y - mu) ** 2) / v))

    res = minimize(nll, x0=[float(np.mean(y)), math.log(max(1e-4, float(np.var(y))))], method="BFGS")
    return float(res.x[0]), float(math.sqrt(math.exp(res.x[1])))


def calibrate_estimate(log_hr: float, se: float, mu_null: float, sigma_null: float) -> Dict[str, float]:
    se_cal = math.sqrt(se ** 2 + sigma_null ** 2)
    theta_cal = log_hr - mu_null
    z_cal = theta_cal / max(se_cal, 1e-12)
    p_cal = float(2.0 * (1.0 - norm.cdf(abs(z_cal))))
    return {
        "calibrated_hr": round(math.exp(theta_cal), 4),
        "calibrated_ci95_low": round(math.exp(theta_cal - 1.96 * se_cal), 4),
        "calibrated_ci95_high": round(math.exp(theta_cal + 1.96 * se_cal), 4),
        "calibrated_p": round(p_cal, 6),
    }


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = max(rmax, min(1.0, pvals[idx] * (m - rank)))
        adj[idx] = rmax
    return [round(float(v), 6) for v in adj]


def run_schuemie_calibration(master_data: Dict) -> Dict:
    det = master_data["detailed_cohort_and_sensitivity_results"]
    nc_records = []
    for nc_key in ["Tier3_NegativeControl_NC1", "Tier3_NegativeControl_NC2", "Tier3_NegativeControl_NC3"]:
        sc = det[nc_key]["chosen_primary_scheme"]
        m = det[nc_key]["runs_24h"][sc]["meta"]
        log_hr = math.log(float(m["pooled_hr"]))
        se = (math.log(float(m["ci95_high"])) - math.log(float(m["ci95_low"]))) / (2.0 * 1.96)
        nc_records.append({"tier": nc_key, "log_hr": log_hr, "se": se})

    nc_df = pd.DataFrame(nc_records)
    # 1A: 全部 3 个阴性对照经验零分布
    mu_3nc, sig_3nc = fit_empirical_null_mle(nc_df["log_hr"].tolist(), nc_df["se"].tolist(), fix_zero_mean=False)
    # 1B: 剔除姑息阿片混杂 NC1 后的干净阴性对照 (NC2 + NC3)
    clean_df = nc_df[nc_df["tier"] != "Tier3_NegativeControl_NC1"]
    mu_2nc, sig_2nc = fit_empirical_null_mle(clean_df["log_hr"].tolist(), clean_df["se"].tolist(), fix_zero_mean=False)
    # 1C: 最严苛零均值保守方差膨胀模型 (固定 mu_null = 0, 把阴性对照全部正向偏倚当作对称噪声方差!)
    _, sig_cons_all = fit_empirical_null_mle(nc_df["log_hr"].tolist(), nc_df["se"].tolist(), fix_zero_mean=True)
    _, sig_cons_clean = fit_empirical_null_mle(clean_df["log_hr"].tolist(), clean_df["se"].tolist(), fix_zero_mean=True)

    calibrated_rows = []
    for srow in master_data["summary_table"]:
        tier = srow["osf_tier"]
        sc = det[tier]["chosen_primary_scheme"]
        m = det[tier]["runs_24h"][sc]["meta"]
        lhr = math.log(float(m["pooled_hr"]))
        se = (math.log(float(m["ci95_high"])) - math.log(float(m["ci95_low"]))) / (2.0 * 1.96)

        c_full = calibrate_estimate(lhr, se, mu_3nc, sig_3nc)
        c_clean = calibrate_estimate(lhr, se, mu_2nc, sig_2nc)
        c_zero_clean = calibrate_estimate(lhr, se, 0.0, sig_cons_clean)
        c_zero_all = calibrate_estimate(lhr, se, 0.0, sig_cons_all)

        calibrated_rows.append(
            {
                "osf_tier": tier,
                "drug_a": srow["drug_a"],
                "drug_b": srow["drug_b"],
                "delta_prs": srow["delta_prs"],
                "raw_pooled_hr": m["pooled_hr"],
                "raw_p": round(float(m["p_value"]), 6),
                "cal_full3nc_hr": c_full["calibrated_hr"],
                "cal_full3nc_p": c_full["calibrated_p"],
                "cal_clean2nc_hr": c_clean["calibrated_hr"],
                "cal_clean2nc_p": c_clean["calibrated_p"],
                "cal_zeromean_clean_hr": c_zero_clean["calibrated_hr"],
                "cal_zeromean_clean_ci95": f"{c_zero_clean['calibrated_ci95_low']}-{c_zero_clean['calibrated_ci95_high']}",
                "cal_zeromean_clean_p": c_zero_clean["calibrated_p"],
                "cal_zeromean_all3nc_p": c_zero_all["calibrated_p"],
            }
        )

    cal_df = pd.DataFrame(calibrated_rows)
    t1 = cal_df["osf_tier"].str.startswith("Tier1_")
    cal_df.loc[t1, "holm_p_zeromean_clean"] = holm_adjust(cal_df.loc[t1, "cal_zeromean_clean_p"].tolist())
    cal_df.loc[t1, "holm_p_clean2nc"] = holm_adjust(cal_df.loc[t1, "cal_clean2nc_p"].tolist())
    cal_df.to_csv(SUPP_OUT_DIR / "schuemie_empirical_calibration_11trials.csv", index=False)

    return {
        "null_distributions_fitted": {
            "full_3_negative_controls_NC1_NC2_NC3": {"mu_null": round(mu_3nc, 4), "sigma_null": round(sig_3nc, 4)},
            "clean_2_negative_controls_NC2_NC3": {"mu_null": round(mu_2nc, 4), "sigma_null": round(sig_2nc, 4)},
            "conservative_zero_mean_clean_NC2_NC3": {"mu_null": 0.0, "sigma_null": round(sig_cons_clean, 4)},
            "ultra_conservative_zero_mean_all_NC1_3": {"mu_null": 0.0, "sigma_null": round(sig_cons_all, 4)},
        },
        "calibrated_table": cal_df.to_dict(orient="records"),
    }


# ==============================================================================
# 模块 2: 提取四大队列 P3 深度临床补充特征 (机械通气、非择期入科、感染部位、Propofol 剂量)
# ==============================================================================
def extract_p3_supplemental_covariates() -> pd.DataFrame:
    con = duckdb.connect()
    frames = []

    # 1. eICU-CRD v2.0: 机械通气 (apacheApsVar vent/intubated), 手术室来源剔除 (patient), 肺源性脓毒症, 首24h Propofol 滴速
    e_dir = DB_ROOT / "eICU-CRD_v2.0"
    print("[Supplement] 提取 eICU-CRD 机械通气、非择期入科、感染解剖部位与 Propofol 输注速率...", flush=True)
    e_df = con.execute(f"""
        WITH pat AS (
            SELECT
                CAST(patientunitstayid AS VARCHAR) AS stay_id,
                CASE WHEN hospitaladmitsource ILIKE '%Operating Room%' OR unitadmitsource ILIKE '%Operating Room%' OR unitadmitsource ILIKE '%PACU%'
                     THEN 0 ELSE 1 END AS is_unplanned_non_or,
                CASE WHEN apacheadmissiondx ILIKE '%pneumonia%' OR apacheadmissiondx ILIKE '%pulmonary%' OR apacheadmissiondx ILIKE '%respiratory%'
                     THEN 1 ELSE 0 END AS dx_pulm_pat
            FROM read_csv_auto('{(e_dir/'patient.csv.gz').as_posix()}', ignore_errors=true)
            WHERE unitvisitnumber = 1
        ),
        aps AS (
            SELECT
                CAST(patientunitstayid AS VARCHAR) AS stay_id,
                MAX(CASE WHEN TRY_CAST(vent AS INTEGER) = 1 OR TRY_CAST(intubated AS INTEGER) = 1 THEN 1 ELSE 0 END) AS mech_vent
            FROM read_csv_auto('{(e_dir/'apacheApsVar.csv.gz').as_posix()}', ignore_errors=true)
            GROUP BY 1
        ),
        pulm_dx AS (
            SELECT
                CAST(patientunitstayid AS VARCHAR) AS stay_id,
                MAX(CASE WHEN diagnosisstring ILIKE '%pneumonia%' OR diagnosisstring ILIKE '%pulmonary%' OR diagnosisstring ILIKE '%ARDS%'
                         THEN 1 ELSE 0 END) AS dx_pulm_diag
            FROM read_csv_auto('{(e_dir/'diagnosis.csv.gz').as_posix()}', ignore_errors=true)
            WHERE diagnosisoffset BETWEEN -1440 AND 1440
            GROUP BY 1
        ),
        prop_rate AS (
            SELECT
                CAST(patientunitstayid AS VARCHAR) AS stay_id,
                COUNT(*) AS n_prop_records,
                MEDIAN(
                    CASE
                        WHEN drugname ILIKE '%mcg/kg/min%' AND TRY_CAST(drugrate AS DOUBLE) BETWEEN 1 AND 150
                            THEN TRY_CAST(drugrate AS DOUBLE)
                        WHEN drugname ILIKE '%ml/hr%' AND TRY_CAST(drugrate AS DOUBLE) BETWEEN 1 AND 100
                            THEN TRY_CAST(drugrate AS DOUBLE) * 2.38
                        ELSE NULL
                    END
                ) AS prop_equiv_dose
            FROM read_csv_auto('{(e_dir/'infusionDrug.csv.gz').as_posix()}', ignore_errors=true)
            WHERE drugname ILIKE '%propofol%' AND infusionoffset BETWEEN -360 AND 2880
            GROUP BY 1
        )
        SELECT
            'eICU-CRD_v2.0' AS cohort,
            p.stay_id,
            COALESCE(a.mech_vent, CASE WHEN COALESCE(pr.n_prop_records, 0) >= 2 THEN 1 ELSE 0 END) AS confirmed_vent_or_sustained,
            p.is_unplanned_non_or AS unplanned_urgent,
            CASE WHEN p.dx_pulm_pat = 1 OR COALESCE(d.dx_pulm_diag, 0) = 1 THEN 1 ELSE 0 END AS pulmonary_sepsis,
            pr.prop_equiv_dose AS propofol_24h_dose_metric
        FROM pat p
        LEFT JOIN aps a ON p.stay_id = a.stay_id
        LEFT JOIN pulm_dx d ON p.stay_id = d.stay_id
        LEFT JOIN prop_rate pr ON p.stay_id = pr.stay_id
    """).df()
    frames.append(e_df)

    # 2. AmsterdamUMCdb v1.0.2: urgency=1 非择期急诊入科, 持续镇静时长 >= 120 min, 首 24h Propofol 累积剂量 (mg)
    print("[Supplement] 提取 AmsterdamUMCdb urgency 非择期标志、持续泵注时长与首 24h Propofol 累积毫克数...", flush=True)
    adm_pq = (STAGING_DIR / "amsterdam/admissions.parquet").as_posix()
    drg_pq = (STAGING_DIR / "amsterdam/drugitems.parquet").as_posix()
    am_df = con.execute(f"""
        WITH adm AS (
            SELECT
                CAST(admissionid AS VARCHAR) AS stay_id,
                CASE WHEN TRY_CAST(urgency AS INTEGER) = 1 THEN 1 ELSE 0 END AS unplanned_urgent
            FROM read_parquet('{adm_pq}')
            WHERE admissioncount = 1
        ),
        sed AS (
            SELECT
                CAST(admissionid AS VARCHAR) AS stay_id,
                SUM(CASE WHEN item ILIKE '%propofol%' OR item ILIKE '%diprivan%' THEN COALESCE(TRY_CAST(dose AS DOUBLE), 0.0) ELSE 0.0 END) AS prop_mg_24h,
                SUM(CASE WHEN item ILIKE '%propofol%' OR item ILIKE '%diprivan%' OR item ILIKE '%midazolam%' OR item ILIKE '%dormicum%'
                         THEN COALESCE(TRY_CAST(duration AS DOUBLE), 60.0) ELSE 0.0 END) AS sed_dur_min
            FROM read_parquet('{drg_pq}')
            WHERE start BETWEEN -3600000 AND 129600000
            GROUP BY 1
        )
        SELECT
            'AmsterdamUMCdb_v1.0.2' AS cohort,
            a.stay_id,
            CASE WHEN COALESCE(s.sed_dur_min, 0) >= 120.0 THEN 1 ELSE 0 END AS confirmed_vent_or_sustained,
            a.unplanned_urgent,
            CAST(NULL AS INTEGER) AS pulmonary_sepsis,
            CASE WHEN COALESCE(s.prop_mg_24h, 0) > 0 THEN s.prop_mg_24h ELSE NULL END AS propofol_24h_dose_metric
        FROM adm a
        LEFT JOIN sed s ON a.stay_id = s.stay_id
    """).df()
    frames.append(am_df)

    # 3. HiRID v1.1.1: 持续镇静记录数 (>=3 小时给药事件) 与首 24h Propofol 累积剂量 (mg)
    print("[Supplement] 提取 HiRID 持续给药频次与首 24h Propofol 累积剂量 (mg)...", flush=True)
    gen_pq = (STAGING_DIR / "hirid/general_table.parquet").as_posix()
    pha_pq = (STAGING_DIR / "hirid/pharma_records.parquet").as_posix()
    hi_df = con.execute(f"""
        WITH gen AS (
            SELECT
                patientid,
                CAST(patientid AS VARCHAR) AS stay_id,
                TRY_CAST(admissiontime AS TIMESTAMP) AS admit_dt
            FROM read_parquet('{gen_pq}')
        ),
        sed AS (
            SELECT
                g.stay_id,
                COUNT(*) AS n_sed_records,
                SUM(CASE WHEN pr.pharmaid IN (1000491, 1001050, 1001052, 1001053, 208, 1000691, 1000699)
                         THEN COALESCE(TRY_CAST(pr.givendose AS DOUBLE), 0.0) ELSE 0.0 END) AS prop_mg_24h
            FROM read_parquet('{pha_pq}') pr
            JOIN gen g ON pr.patientid = g.patientid
            WHERE pr.pharmaid IN (1000491, 1001050, 1001052, 1001053, 208, 1000691, 1000699, 1000700, 1001051, 1001054, 1000902, 251, 252)
              AND TRY_CAST(pr.givenat AS TIMESTAMP) BETWEEN g.admit_dt - INTERVAL '1 hour' AND g.admit_dt + INTERVAL '36 hours'
            GROUP BY 1
        )
        SELECT
            'HiRID_v1.1.1' AS cohort,
            g.stay_id,
            CASE WHEN COALESCE(s.n_sed_records, 0) >= 3 THEN 1 ELSE 0 END AS confirmed_vent_or_sustained,
            1 AS unplanned_urgent,
            CAST(NULL AS INTEGER) AS pulmonary_sepsis,
            CASE WHEN COALESCE(s.prop_mg_24h, 0) > 0 THEN s.prop_mg_24h ELSE NULL END AS propofol_24h_dose_metric
        FROM gen g
        LEFT JOIN sed s ON g.stay_id = s.stay_id
    """).df()
    frames.append(hi_df)

    # 4. MC-MED v1.0.1: 急诊 100% 非择期 (unplanned_urgent=1), ICD-10/Dx_name 肺源性脓毒症分层
    print("[Supplement] 提取 MC-MED 感染解剖来源 (肺源 vs 非肺源)...", flush=True)
    p_vis = (DB_ROOT / "MC-MED_v1.0.1/data/visits.csv").as_posix()
    mc_df = con.execute(f"""
        SELECT
            'MC-MED_v1.0.1' AS cohort,
            CAST(CSN AS VARCHAR) AS stay_id,
            1 AS confirmed_vent_or_sustained,
            1 AS unplanned_urgent,
            CASE WHEN Dx_ICD10 ILIKE '%J12%' OR Dx_ICD10 ILIKE '%J13%' OR Dx_ICD10 ILIKE '%J14%'
                   OR Dx_ICD10 ILIKE '%J15%' OR Dx_ICD10 ILIKE '%J16%' OR Dx_ICD10 ILIKE '%J17%'
                   OR Dx_ICD10 ILIKE '%J18%' OR Dx_ICD10 ILIKE '%J96%'
                   OR Dx_name ILIKE '%pneumonia%' OR Dx_name ILIKE '%respiratory%' OR Dx_name ILIKE '%pulmonary%'
                 THEN 1 ELSE 0 END AS pulmonary_sepsis,
            CAST(NULL AS DOUBLE) AS propofol_24h_dose_metric
        FROM read_csv_auto('{p_vis}', ignore_errors=true)
    """).df()
    frames.append(mc_df)

    return pd.concat(frames, ignore_index=True)


def run_subset_meta(
    tte_mod,
    cohort_df: pd.DataFrame,
    exp_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    atc4: str,
    drug_a: str,
    drug_b: str,
    label: str,
    weight_scheme: str = "overlap",
) -> Dict:
    coh_res = []
    for coh_name, sub_c in cohort_df.groupby("cohort"):
        sub_e = exp_df[(exp_df["cohort"] == coh_name) & (exp_df["stay_id"].isin(sub_c["stay_id"]))]
        sub_o = outcomes_df[(outcomes_df["cohort"] == coh_name) & (outcomes_df["stay_id"].isin(sub_c["stay_id"]))]
        r = tte_mod.run_single_cohort_ccw_tte(
            sub_c, sub_e, sub_o, atc4, drug_a, drug_b, grace_hours=24.0, weight_scheme=weight_scheme
        )
        if r is not None:
            coh_res.append(r)
    meta = tte_mod.random_effects_meta([x["log_hr"] for x in coh_res], [x["se_log_hr"] for x in coh_res])
    return {
        "analysis_label": label,
        "drug_a": drug_a,
        "drug_b": drug_b,
        "weight_scheme": weight_scheme,
        "n_cohorts": len(coh_res),
        "total_initiators_a": int(sum(x["n_initiators_a"] for x in coh_res)),
        "total_initiators_b": int(sum(x["n_initiators_b"] for x in coh_res)),
        "max_post_smd": round(float(max([x["max_smd_ipcw"] for x in coh_res], default=float("nan"))), 3),
        "meta": meta,
        "per_cohort": [
            {
                "cohort": x["cohort"],
                "n_a": x["n_initiators_a"],
                "n_b": x["n_initiators_b"],
                "hr": x["hr"],
                "ci95": [x["ci95_low"], x["ci95_high"]],
                "p": x["p_value"],
                "rd28": x["marginal_rd_28d"],
                "smd_post": x["max_smd_ipcw"],
            }
            for x in coh_res
        ],
    }


def main() -> None:
    SUPP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    master_data = json.loads(MASTER_JSON.read_text(encoding="utf-8"))
    tte_mod = import_module("07_clone_censor_weight_tte")

    print("================ [1/3] 运行 Schuemie 经验零分布系统误差校准 ================", flush=True)
    schuemie_res = run_schuemie_calibration(master_data)
    for r in schuemie_res["calibrated_table"][:3]:
        print(
            f"  [{r['osf_tier']}] {r['drug_a']} vs {r['drug_b']} | Raw HR={r['raw_pooled_hr']} (p={r['raw_p']}) | "
            f"Conservative Zero-Mean Calibrated p={r['cal_zeromean_clean_p']} (Holm={r.get('holm_p_zeromean_clean')}) | "
            f"Clean-2NC Shifted HR={r['cal_clean2nc_hr']} (p={r['cal_clean2nc_p']})",
            flush=True,
        )

    print("\n================ [2/3] 运行 P3 (Propofol vs. Midazolam) 六维深度敏感性分析 ================", flush=True)
    cohort_df = pd.read_parquet(BLINDED_DIR / "sepsis_cohort_blinded.parquet")
    exp_df = pd.read_parquet(BLINDED_DIR / "sepsis_drug_exposures_blinded.parquet")
    vault = pd.read_parquet(VAULT_PATH)
    vault["followup_hours_from_t0"] = np.maximum(0.5, vault["followup_hours_from_admit"] - vault["t0_offset_hours"])
    outcomes_df = vault[["cohort", "stay_id", "mortality_primary", "followup_hours_from_t0"]].copy()

    supp_cov = extract_p3_supplemental_covariates()
    enriched_df = cohort_df.merge(supp_cov, on=["cohort", "stay_id"], how="left")

    p3_suite = []

    # S-P3.1: 确诊机械通气 / 持续镇静亚组
    c_vent = enriched_df[enriched_df["confirmed_vent_or_sustained"] == 1].copy()
    p3_suite.append(
        run_subset_meta(
            tte_mod, c_vent, exp_df, outcomes_df, "N01AX_SED", "Propofol", "Midazolam",
            "S-P3.1_Confirmed_Ventilated_or_Sustained_Sedation"
        )
    )

    # S-P3.2: 纯非择期急诊重症入科亚组 (剔除 AmsterdamUMCdb urgency=0 与 eICU OR/PACU 转入)
    c_unplan = enriched_df[enriched_df["unplanned_urgent"] == 1].copy()
    p3_suite.append(
        run_subset_meta(
            tte_mod, c_unplan, exp_df, outcomes_df, "N01AX_SED", "Propofol", "Midazolam",
            "S-P3.2_Strictly_Unplanned_Emergency_Sepsis_Excl_Elective_PostOp"
        )
    )

    # S-P3.2b: 双重严苛交集 (既是非择期急诊入科 + 又是持续机械通气/持续镇静!)
    c_both = enriched_df[(enriched_df["unplanned_urgent"] == 1) & (enriched_df["confirmed_vent_or_sustained"] == 1)].copy()
    p3_suite.append(
        run_subset_meta(
            tte_mod, c_both, exp_df, outcomes_df, "N01AX_SED", "Propofol", "Midazolam",
            "S-P3.2b_Unplanned_Emergency_AND_Sustained_Ventilated"
        )
    )

    # S-P3.3: 脓毒性休克 (Vasopressor=1) vs 非休克脓毒症 (Vasopressor=0)
    c_shock = enriched_df[enriched_df["baseline_vasopressor"] == 1].copy()
    c_noshock = enriched_df[enriched_df["baseline_vasopressor"] == 0].copy()
    p3_suite.append(
        run_subset_meta(
            tte_mod, c_shock, exp_df, outcomes_df, "N01AX_SED", "Propofol", "Midazolam",
            "S-P3.3a_Septic_Shock_Baseline_Vasopressor_Yes"
        )
    )
    p3_suite.append(
        run_subset_meta(
            tte_mod, c_noshock, exp_df, outcomes_df, "N01AX_SED", "Propofol", "Midazolam",
            "S-P3.3b_Non_Shock_Sepsis_Baseline_Vasopressor_No"
        )
    )

    # S-P3.4: 肺部感染源 (Pulmonary/Pneumonia) vs 非肺部感染源 (Non-Pulmonary)
    c_pulm = enriched_df[enriched_df["pulmonary_sepsis"] == 1].copy()
    c_nonpulm = enriched_df[enriched_df["pulmonary_sepsis"] == 0].copy()
    p3_suite.append(
        run_subset_meta(
            tte_mod, c_pulm, exp_df, outcomes_df, "N01AX_SED", "Propofol", "Midazolam",
            "S-P3.4a_Pulmonary_Pneumonia_Sepsis"
        )
    )
    p3_suite.append(
        run_subset_meta(
            tte_mod, c_nonpulm, exp_df, outcomes_df, "N01AX_SED", "Propofol", "Midazolam",
            "S-P3.4b_Non_Pulmonary_Extrathoracic_Sepsis"
        )
    )

    # S-P3.5: Propofol 首 24h 剂量强度反应 (按队列内 Propofol 使用者首24h剂量中位数切分 Low/Mod vs High Dose vs Midazolam)
    low_prop_cohorts, high_prop_cohorts = [], []
    for coh_name, sub_c in enriched_df[enriched_df["cohort"].isin(["AmsterdamUMCdb_v1.0.2", "HiRID_v1.1.1", "eICU-CRD_v2.0"])].groupby("cohort"):
        prop_stays = set(
            exp_df[
                (exp_df["cohort"] == coh_name)
                & (exp_df["generic_name"] == "Propofol")
                & (exp_df["first_exposure_hours_from_t0"].between(-0.5, 24.0))
            ]["stay_id"]
        )
        prop_doses = sub_c[sub_c["stay_id"].isin(prop_stays)]["propofol_24h_dose_metric"].dropna()
        if len(prop_doses) < 60:
            continue
        med_d = float(prop_doses.median())
        is_prop = sub_c["stay_id"].isin(prop_stays)
        has_d = sub_c["propofol_24h_dose_metric"].notna()
        # Low-to-moderate Propofol arm vs all non-Propofol (Midazolam/early death)
        low_keep = (~is_prop) | (is_prop & has_d & (sub_c["propofol_24h_dose_metric"] <= med_d))
        high_keep = (~is_prop) | (is_prop & has_d & (sub_c["propofol_24h_dose_metric"] > med_d))
        low_prop_cohorts.append(sub_c[low_keep])
        high_prop_cohorts.append(sub_c[high_keep])

    if low_prop_cohorts:
        p3_suite.append(
            run_subset_meta(
                tte_mod, pd.concat(low_prop_cohorts, ignore_index=True), exp_df, outcomes_df,
                "N01AX_SED", "Propofol", "Midazolam",
                "S-P3.5a_Low_to_Moderate_24h_Dose_Propofol_vs_Midazolam"
            )
        )
        p3_suite.append(
            run_subset_meta(
                tte_mod, pd.concat(high_prop_cohorts, ignore_index=True), exp_df, outcomes_df,
                "N01AX_SED", "Propofol", "Midazolam",
                "S-P3.5b_High_24h_Dose_Propofol_vs_Midazolam"
            )
        )

    # S-P3.6: 镇静类三药闭合三角与 NEJM MENDS2 RCT 对齐检验 (Dexmedetomidine vs Midazolam & Propofol vs Dexmedetomidine)
    p3_suite.append(
        run_subset_meta(
            tte_mod, enriched_df, exp_df, outcomes_df, "N01AX_SED", "Dexmedetomidine", "Midazolam",
            "S-P3.6a_Sedative_Triangle_Dexmedetomidine_vs_Midazolam_dPRS_0.691"
        )
    )
    p3_suite.append(
        run_subset_meta(
            tte_mod, enriched_df, exp_df, outcomes_df, "N01AX_SED", "Propofol", "Dexmedetomidine",
            "S-P3.6b_MENDS2_RCT_Benchmark_Propofol_vs_Dexmedetomidine_dPRS_0.114"
        )
    )

    p3_flat = []
    for item in p3_suite:
        m = item["meta"]
        print(
            f"  [{item['analysis_label']}] k={item['n_cohorts']} (N={item['total_initiators_a']}/{item['total_initiators_b']}) | "
            f"HR={m.get('pooled_hr')} ({m.get('ci95_low')}-{m.get('ci95_high')}, p={m.get('p_value', float('nan')):.4g}) | "
            f"I2={m.get('I2_pct')}% | maxSMD={item['max_post_smd']}",
            flush=True,
        )
        p3_flat.append(
            {
                "analysis_label": item["analysis_label"],
                "drug_a": item["drug_a"],
                "drug_b": item["drug_b"],
                "n_cohorts": item["n_cohorts"],
                "n_initiators_a": item["total_initiators_a"],
                "n_initiators_b": item["total_initiators_b"],
                "max_post_smd": item["max_post_smd"],
                "pooled_hr": m.get("pooled_hr"),
                "ci95_low": m.get("ci95_low"),
                "ci95_high": m.get("ci95_high"),
                "p_value": m.get("p_value"),
                "I2_pct": m.get("I2_pct"),
                "e_value_point": m.get("e_value_point"),
                "e_value_ci": m.get("e_value_ci"),
            }
        )
    pd.DataFrame(p3_flat).to_csv(SUPP_OUT_DIR / "p3_propofol_midazolam_6axis_sensitivity.csv", index=False)

    print("\n================ [3/3] OSF Other Planned Analysis #2: 微观 ΔPRS vs 宏观 log(HR) 连续校准 ================", flush=True)
    # 检验在全部 11 项锁定试验中，以及剔除受严重适应症反混杂干扰的姑息吗啡(P1/NC1)与升级抗菌谱(P2/S3)后的宿主支持治疗对中，ΔPRS 与临床 log(HR) 的一致性
    s_tbl = pd.DataFrame(master_data["summary_table"])
    s_tbl["log_hr"] = np.log(s_tbl["pooled_hr"].astype(float))
    r_all, p_all = spearmanr(s_tbl["delta_prs"], s_tbl["log_hr"])
    host_support_mask = ~s_tbl["osf_tier"].isin(
        ["Tier1_Primary_P1", "Tier3_NegativeControl_NC1", "Tier1_Primary_P2", "Tier2B_SecondaryModerate_S3"]
    )
    sub_host = s_tbl[host_support_mask]
    r_host_sp, p_host_sp = spearmanr(sub_host["delta_prs"], sub_host["log_hr"])
    r_host_pe, p_host_pe = pearsonr(sub_host["delta_prs"], sub_host["log_hr"])

    cont_cal = {
        "all_11_locked_trials_including_palliative_opioid_and_abx_escalation": {
            "n_pairs": int(len(s_tbl)),
            "spearman_r_delta_prs_vs_log_hr": round(float(r_all), 4),
            "spearman_p": round(float(p_all), 4),
        },
        "non_antibiotic_non_palliative_host_support_trials_7_pairs": {
            "n_pairs": int(len(sub_host)),
            "included_tiers": sub_host["osf_tier"].tolist(),
            "spearman_r_delta_prs_vs_log_hr": round(float(r_host_sp), 4),
            "spearman_p": round(float(p_host_sp), 4),
            "pearson_r_delta_prs_vs_log_hr": round(float(r_host_pe), 4),
            "pearson_p": round(float(p_host_pe), 4),
        },
    }
    print(json.dumps(cont_cal, indent=2, ensure_ascii=False), flush=True)

    full_supp = {
        "analysis_governance_tag": "POST_OSF_EXPLORATORY_SUPPLEMENT_TO_5VXFT",
        "osf_preregistration_url": "https://osf.io/5vxft",
        "primary_master_results_untouched": True,
        "module_1_schuemie_empirical_calibration": schuemie_res,
        "module_2_p3_propofol_midazolam_deep_sensitivity": p3_suite,
        "module_3_continuous_micro_macro_calibration": cont_cal,
    }
    out_json = SUPP_OUT_DIR / "POST_OSF_5VXFT_SUPPLEMENT_MASTER.json"
    out_json.write_text(json.dumps(full_supp, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[全部补充分析已完成] 归档于: {out_json}", flush=True)


if __name__ == "__main__":
    main()
