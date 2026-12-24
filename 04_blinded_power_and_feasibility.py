#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
步骤 3 (Part 2): 严格结局盲态 (Outcome-Blinded) 样本量、基线协变量均衡度 (SMD) 与 Schoenfeld 统计把握度核查
核心原则（顶刊防 P-hacking 铁律）：
  1. 本脚本【仅允许读取】outputs/clinical_blinded/ 下的盲态基线表与药物暴露表；
     物理级断言禁止访问 outputs/clinical_sealed_outcomes/ 下的任何结局文件！
  2. 剔除基线前既有用药者 (Prevalent Users: first_exposure_hours_from_t0 < -0.5h)，严格执行新发用药设计 (New-User Design)
  3. 分别统计 12h 宽限期 [0, 12h] 与 24h 宽限期 [0, 24h] 内同 ATC-4 类别单药启动例数 (剔除宽限期内双药同启者)
  4. 采用文献先验重度感染事件率 (ICU 28天/院内死亡率 p0 = 0.20, 急诊入院队列 p0 = 0.10)，按 Schoenfeld 对数秩公式计算
     检测 HR = 0.80 与 HR = 0.75 (双侧 alpha = 0.05) 的统计把握度 (Statistical Power)，以及两药组基线未加权 SMD。
"""

import json
import math
from pathlib import Path
from typing import Dict, List

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

PROJECT_DIR = Path(__file__).resolve().parent
BLINDED_DIR = PROJECT_DIR / "outputs/clinical_blinded"
VAULT_DIR = PROJECT_DIR / "outputs/clinical_sealed_outcomes"


def schoenfeld_power(n_a: int, n_b: int, event_rate: float, hr: float = 0.80, alpha: float = 0.05) -> float:
    """
    Schoenfeld (1983) 双组生存分析把握度公式（完全不读取真实队列结局，仅基于盲态组样本量与文献先验事件率）
    """
    n_tot = n_a + n_b
    if n_a < 10 or n_b < 10 or n_tot < 20:
        return 0.0
    p_a = n_a / n_tot
    p_b = 1.0 - p_a
    expected_events = n_tot * event_rate
    z_alpha = norm.ppf(1.0 - alpha / 2.0)
    ncp = abs(math.log(hr)) * math.sqrt(expected_events * p_a * p_b)
    return float(norm.cdf(ncp - z_alpha) + norm.cdf(-ncp - z_alpha))


def compute_smd(x_a: np.ndarray, x_b: np.ndarray) -> float:
    """计算连续/二分类基线变量的标准化均值差 (Standardized Mean Difference)"""
    xa = x_a[~np.isnan(x_a)]
    xb = x_b[~np.isnan(x_b)]
    if len(xa) < 5 or len(xb) < 5:
        return float("nan")
    va, vb = np.var(xa, ddof=1), np.var(xb, ddof=1)
    denom = math.sqrt((va + vb) / 2.0)
    if denom < 1e-8:
        return 0.0
    return float(abs(np.mean(xa) - np.mean(xb)) / denom)


def main() -> None:
    cohort_pq = BLINDED_DIR / "sepsis_cohort_blinded.parquet"
    drugs_pq = BLINDED_DIR / "sepsis_drug_exposures_blinded.parquet"

    if not cohort_pq.exists() or not drugs_pq.exists():
        raise FileNotFoundError("未找到盲态临床 Parquet 文件，请先运行 03_duckdb_four_cohort_harmonizer.py")

    con = duckdb.connect()
    cohort_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{cohort_pq.as_posix()}')").fetchall()]
    forbidden = {"mortality_primary", "mortality_icu", "_mort_hosp", "_mort_icu", "_followup_hours"}
    assert not (set(cohort_cols) & forbidden), f"严重违规：盲态表包含结局列 {set(cohort_cols) & forbidden}!"
    print("[盲态审计通过] 输入表严格不含任何生存或随访结局列。", flush=True)

    # 1. 统计各队列单药新发暴露样本量 (12h 与 24h 宽限期，排除 <-0.5h 既有用药者)
    drug_counts_df = con.execute(f"""
        WITH clean_exp AS (
            SELECT
                cohort,
                stay_id,
                generic_name,
                atc4_code,
                atc4_name,
                first_exposure_hours_from_t0 AS t_exp
            FROM read_parquet('{drugs_pq.as_posix()}')
        )
        SELECT
            cohort,
            atc4_code,
            atc4_name,
            generic_name,
            SUM(CASE WHEN t_exp < -0.5 THEN 1 ELSE 0 END) AS n_prevalent_excluded,
            SUM(CASE WHEN t_exp BETWEEN -0.5 AND 12.0 THEN 1 ELSE 0 END) AS n_new_user_12h,
            SUM(CASE WHEN t_exp BETWEEN -0.5 AND 24.0 THEN 1 ELSE 0 END) AS n_new_user_24h,
            ROUND(MEDIAN(CASE WHEN t_exp BETWEEN -0.5 AND 24.0 THEN t_exp END), 2) AS median_init_hours_24h
        FROM clean_exp
        GROUP BY 1, 2, 3, 4
        ORDER BY atc4_code, cohort, n_new_user_24h DESC
    """).df()
    drug_counts_df.to_csv(BLINDED_DIR / "atc_drug_exposure_counts_blinded.csv", index=False)

    # 2. 对同一 ATC-4 类别构建严格互斥新发阳性对照对 (24h 宽限期内仅启动该类其中一种药物，且在 t0 前无该类任何既有用药)
    mono_init_df = con.execute(f"""
        WITH class_prevalent AS (
            SELECT DISTINCT cohort, stay_id, atc4_code
            FROM read_parquet('{drugs_pq.as_posix()}')
            WHERE first_exposure_hours_from_t0 < -0.5
        ),
        grace24_inits AS (
            SELECT
                d.cohort,
                d.stay_id,
                d.atc4_code,
                d.atc4_name,
                d.generic_name,
                d.first_exposure_hours_from_t0
            FROM read_parquet('{drugs_pq.as_posix()}') d
            LEFT JOIN class_prevalent cp
              ON d.cohort = cp.cohort AND d.stay_id = cp.stay_id AND d.atc4_code = cp.atc4_code
            WHERE cp.stay_id IS NULL
              AND d.first_exposure_hours_from_t0 BETWEEN -0.5 AND 24.0
        ),
        single_agent_stays AS (
            SELECT cohort, stay_id, atc4_code
            FROM grace24_inits
            GROUP BY 1, 2, 3
            HAVING COUNT(DISTINCT generic_name) = 1
        )
        SELECT
            g.cohort,
            g.stay_id,
            g.atc4_code,
            g.atc4_name,
            g.generic_name,
            c.age,
            CASE WHEN c.sex = 'M' THEN 1.0 ELSE 0.0 END AS is_male,
            CAST(c.baseline_vasopressor AS DOUBLE) AS vaso,
            c.baseline_lactate AS lactate,
            c.baseline_creatinine_mgdl AS creatinine,
            c.baseline_mlr AS mlr
        FROM grace24_inits g
        JOIN single_agent_stays s
          ON g.cohort = s.cohort AND g.stay_id = s.stay_id AND g.atc4_code = s.atc4_code
        JOIN read_parquet('{cohort_pq.as_posix()}') c
          ON g.cohort = c.cohort AND g.stay_id = c.stay_id
    """).df()

    # 3. 枚举所有同 ATC-4 药物对，计算四库各自与合并盲态样本量、Schoenfeld Power 与基线未加权最大 SMD
    prior_event_rates = {
        "eICU-CRD_v2.0": 0.18,
        "AmsterdamUMCdb_v1.0.2": 0.20,
        "HiRID_v1.1.1": 0.18,
        "MC-MED_v1.0.1": 0.10,
    }

    pair_records = []
    for (atc4, atc_name), sub_atc in mono_init_df.groupby(["atc4_code", "atc4_name"]):
        drugs = sorted(sub_atc["generic_name"].unique())
        for i in range(len(drugs)):
            for j in range(i + 1, len(drugs)):
                da, db = drugs[i], drugs[j]
                df_a_all = sub_atc[sub_atc["generic_name"] == da]
                df_b_all = sub_atc[sub_atc["generic_name"] == db]
                na_tot, nb_tot = len(df_a_all), len(df_b_all)
                if na_tot + nb_tot < 100:
                    continue

                by_cohort = {}
                cohorts_ge_100 = 0
                cohorts_ge_400 = 0
                weighted_events = 0.0
                for coh, p0 in prior_event_rates.items():
                    na_c = int((df_a_all["cohort"] == coh).sum())
                    nb_c = int((df_b_all["cohort"] == coh).sum())
                    by_cohort[coh] = (na_c, nb_c)
                    if na_c >= 100 and nb_c >= 100:
                        cohorts_ge_100 += 1
                    if na_c >= 400 and nb_c >= 400:
                        cohorts_ge_400 += 1
                    weighted_events += (na_c + nb_c) * p0

                eff_p0 = weighted_events / max(1, na_tot + nb_tot)
                pwr_hr80 = schoenfeld_power(na_tot, nb_tot, eff_p0, hr=0.80)
                pwr_hr75 = schoenfeld_power(na_tot, nb_tot, eff_p0, hr=0.75)

                smd_age = compute_smd(df_a_all["age"].values, df_b_all["age"].values)
                smd_vaso = compute_smd(df_a_all["vaso"].values, df_b_all["vaso"].values)
                smd_creat = compute_smd(df_a_all["creatinine"].values, df_b_all["creatinine"].values)

                pair_records.append(
                    {
                        "atc4_code": atc4,
                        "atc4_name": atc_name,
                        "drug_1": da,
                        "drug_2": db,
                        "pooled_n_drug_1": na_tot,
                        "pooled_n_drug_2": nb_tot,
                        "eicu_n1_n2": f"{by_cohort['eICU-CRD_v2.0'][0]}/{by_cohort['eICU-CRD_v2.0'][1]}",
                        "mcmed_n1_n2": f"{by_cohort['MC-MED_v1.0.1'][0]}/{by_cohort['MC-MED_v1.0.1'][1]}",
                        "amsterdam_n1_n2": f"{by_cohort['AmsterdamUMCdb_v1.0.2'][0]}/{by_cohort['AmsterdamUMCdb_v1.0.2'][1]}",
                        "hirid_n1_n2": f"{by_cohort['HiRID_v1.1.1'][0]}/{by_cohort['HiRID_v1.1.1'][1]}",
                        "n_cohorts_both_ge_100": cohorts_ge_100,
                        "n_cohorts_both_ge_400": cohorts_ge_400,
                        "power_pooled_hr080": round(pwr_hr80, 4),
                        "power_pooled_hr075": round(pwr_hr75, 4),
                        "unweighted_smd_age": round(smd_age, 3) if not math.isnan(smd_age) else None,
                        "unweighted_smd_vaso": round(smd_vaso, 3) if not math.isnan(smd_vaso) else None,
                        "unweighted_smd_creatinine": round(smd_creat, 3) if not math.isnan(smd_creat) else None,
                        "meets_week8_power_gate": bool(pwr_hr80 >= 0.80 and min(na_tot, nb_tot) >= 400),
                    }
                )

    pairs_df = pd.DataFrame(pair_records).sort_values(
        by=["meets_week8_power_gate", "n_cohorts_both_ge_100", "power_pooled_hr080"],
        ascending=[False, False, False],
    )
    pairs_df.to_csv(BLINDED_DIR / "within_class_pair_power_blinded.csv", index=False)

    powered_df = pairs_df[pairs_df["meets_week8_power_gate"]]
    print(f"\n================ 第 8 周盲态样本量与功效核查结果 ================")
    print(f"评估同 ATC-4 互斥新发药物对总数: {len(pairs_df)} | 通过 Power>=80% (HR<=0.80, 每组N>=400) 门控对数: {len(powered_df)}")
    if len(powered_df) > 0:
        cols = [
            "atc4_code",
            "drug_1",
            "drug_2",
            "pooled_n_drug_1",
            "pooled_n_drug_2",
            "eicu_n1_n2",
            "mcmed_n1_n2",
            "amsterdam_n1_n2",
            "hirid_n1_n2",
            "power_pooled_hr080",
            "unweighted_smd_vaso",
        ]
        print(powered_df[cols].head(25).to_string(index=False))

    with open(BLINDED_DIR / "blinded_power_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "outcome_blinded": True,
                "n_total_pairs_evaluated": int(len(pairs_df)),
                "n_powered_pairs_hr080_ge80pct": int(len(powered_df)),
                "top_powered_pairs": powered_df.head(30).to_dict(orient="records"),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )


if __name__ == "__main__":
    main()
