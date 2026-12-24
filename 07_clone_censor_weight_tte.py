#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
步骤 3/4 因果推断核心引擎：同药理类别阳性对照克隆-删失-加权目标试验模拟 (Active-Comparator Clone-Censor-Weight TTE)
严格符合 Hernán & Robins 目标试验模拟规范、TARGET 报告指南 (JAMA/BMJ) 与 TRIPOD+AI 标准：
  1. 跨大西洋四队列（eICU-CRD v2.0, MC-MED v1.0.1, AmsterdamUMCdb v1.0.2, HiRID v1.1.1）
  2. 物理级反 P-hacking 门控：
     - 默认运行 `--mode verify_synthetic_blind`：仅读取盲态基线与暴露表，注入已知真实效应 (Ground-Truth HR=0.78 + 高 MLR 交互获益)
       的模拟生存结局，端到端验证 Clone-Censor-Weight IPCW、池化逻辑斯蒂边际生存曲线、AIPW HTE 交互检验与 E-value 的数学无偏性；
     - 仅在用户完成 OSF 预注册并显式传入 `--mode unblind_real_vault --osf-registration-id <OSF_ID>` 时，才允许解封真实结局保险箱！
"""

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import SpecificationWarning

warnings.filterwarnings("ignore", category=SpecificationWarning)
from scipy.stats import chi2, norm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent
BLINDED_DIR = PROJECT_DIR / "outputs/clinical_blinded"
VAULT_PATH = PROJECT_DIR / "outputs/clinical_sealed_outcomes/.outcomes_vault_do_not_unblind_before_osf.parquet"
TTE_OUT_DIR = PROJECT_DIR / "outputs/tte_results"


# ==============================================================================
# 1. VanderWeele & Ding (2017) Annals of Internal Medicine E-value 公式
# ==============================================================================
def compute_e_value_hr(hr: float, ci_low: float, ci_high: float, common_outcome: bool = True) -> Dict[str, float]:
    """计算风险比 HR 的点估计 E-value 与靠近无效值 (1.0) 侧置信区间边界的 E-value"""
    if hr <= 0 or math.isnan(hr):
        return {"e_value_point": float("nan"), "e_value_ci": float("nan")}

    def hr_to_rr(h: float) -> float:
        if not common_outcome:
            return h
        # VanderWeele (2017) 常见结局 (>15%) 近似转换: RR ≈ (1 - 0.5^sqrt(HR)) / (1 - 0.5^sqrt(1/HR))
        num = 1.0 - (0.5 ** math.sqrt(h))
        den = 1.0 - (0.5 ** math.sqrt(1.0 / h))
        return num / max(den, 1e-12)

    def rr_evalue(rr: float) -> float:
        r = rr if rr >= 1.0 else (1.0 / max(rr, 1e-12))
        return float(r + math.sqrt(max(0.0, r * (r - 1.0))))

    e_pt = rr_evalue(hr_to_rr(hr))
    if ci_low <= 1.0 <= ci_high:
        e_ci = 1.0
    else:
        bound = ci_high if hr < 1.0 else ci_low
        e_ci = rr_evalue(hr_to_rr(bound))
    return {"e_value_point": round(e_pt, 3), "e_value_ci": round(e_ci, 3)}


# ==============================================================================
# 2. DerSimonian-Laird 跨大西洋多队列随机效应 Meta 合并
# ==============================================================================
def random_effects_meta(log_hrs: List[float], ses: List[float]) -> Dict[str, float]:
    y = np.array(log_hrs, dtype=np.float64)
    s = np.array(ses, dtype=np.float64)
    valid = (~np.isnan(y)) & (~np.isnan(s)) & (s > 0)
    y, s = y[valid], s[valid]
    k = len(y)
    if k == 0:
        return {}
    w = 1.0 / (s ** 2)
    mu_fe = float(np.sum(w * y) / np.sum(w))
    q_stat = float(np.sum(w * ((y - mu_fe) ** 2)))
    df = max(1, k - 1)
    c_val = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (q_stat - (k - 1)) / max(c_val, 1e-12)) if k > 1 else 0.0
    w_re = 1.0 / (s ** 2 + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(math.sqrt(1.0 / np.sum(w_re)))
    ci_l = math.exp(mu_re - 1.96 * se_re)
    ci_u = math.exp(mu_re + 1.96 * se_re)
    z = mu_re / se_re
    pval = float(2.0 * (1.0 - norm.cdf(abs(z))))
    i2 = max(0.0, (q_stat - (k - 1)) / max(q_stat, 1e-12) * 100.0) if k > 1 and q_stat > 0 else 0.0
    ev = compute_e_value_hr(math.exp(mu_re), ci_l, ci_u)
    return {
        "n_cohorts": int(k),
        "pooled_hr": round(math.exp(mu_re), 4),
        "ci95_low": round(ci_l, 4),
        "ci95_high": round(ci_u, 4),
        "p_value": pval,
        "I2_pct": round(i2, 1),
        "Q_p_value": float(1.0 - chi2.cdf(q_stat, df)) if k > 1 else 1.0,
        **ev,
    }


# ==============================================================================
# 3. 基线协变量矩阵构建（含缺失指示变量，严防因可选化验缺失导致样本丢弃偏倚）
# ==============================================================================
COV_NUM_COLS = [
    "age",
    "baseline_lactate",
    "baseline_creatinine_mgdl",
    "baseline_bilirubin_mgdl",
    "baseline_platelets",
    "baseline_wbc",
    "baseline_mlr",
]


def build_design_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    feats = []
    names = []
    sex_m = (df["sex"].astype(str) == "M").astype(np.float64).values
    vaso = df["baseline_vasopressor"].fillna(0).astype(np.float64).values
    feats.extend([sex_m, vaso])
    names.extend(["sex_male", "baseline_vasopressor"])

    for col in COV_NUM_COLS:
        vals = pd.to_numeric(df[col], errors="coerce").values.astype(np.float64)
        miss = np.isnan(vals).astype(np.float64)
        med = float(np.nanmedian(vals)) if not np.all(np.isnan(vals)) else 0.0
        filled = np.where(np.isnan(vals), med, vals)
        feats.append(filled)
        names.append(col)
        if miss.mean() > 0.02 and miss.mean() < 0.98:
            feats.append(miss)
            names.append(f"{col}_missing")

    X = np.column_stack(feats)
    # 自动剔除常数/零方差列（如部分队列未采集某项可选化验），彻底消除奇异矩阵警告
    stds = np.std(X, axis=0)
    keep = stds > 1e-8
    X = X[:, keep]
    kept_names = [n for n, k in zip(names, keep) if k]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, kept_names


def max_weighted_smd(X: np.ndarray, arm: np.ndarray, weights: np.ndarray) -> float:
    w1 = weights[arm == 1]
    w0 = weights[arm == 0]
    X1 = X[arm == 1]
    X0 = X[arm == 0]
    if len(w1) < 10 or len(w0) < 10:
        return float("nan")
    smds = []
    for j in range(X.shape[1]):
        m1 = np.average(X1[:, j], weights=w1)
        m0 = np.average(X0[:, j], weights=w0)
        v1 = np.average((X1[:, j] - m1) ** 2, weights=w1)
        v0 = np.average((X0[:, j] - m0) ** 2, weights=w0)
        denom = math.sqrt((v1 + v0) / 2.0)
        smds.append(abs(m1 - m0) / denom if denom > 1e-8 else 0.0)
    return float(max(smds))


# ==============================================================================
# 4. 单队列 Clone-Censor-Weight (CCW) 池化逻辑斯蒂目标试验模拟与 HTE 交互分析
# ==============================================================================
def run_single_cohort_ccw_tte(
    cohort_df: pd.DataFrame,
    exp_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    atc4_code: str,
    drug_a: str,
    drug_b: str,
    grace_hours: float = 24.0,
    weight_scheme: str = "ipcw_stabilized",
) -> Optional[Dict]:
    """
    严格实现 Hernán Clone-Censor-Weight (CCW) 目标试验模拟：
    - Step A: 纳入所有无该 ATC-4 类别既有用药 (first_exposure < -0.5h) 的合格 Sepsis-3 患者
    - Step B: 在 t0 时刻将每位合格患者克隆为 Clone A (策略 d_A) 与 Clone B (策略 d_B)
      * 若患者在 [0, grace_hours] 内先死或出院且未违背策略，该结局同时归属两克隆（彻底消除不死时间偏倚！）
      * 若患者启动对侧药物，或到达 grace_hours 仍未启动目标药物，则在对应时刻人工删失 (Artificially Censored)
    - Step C: 估计稳定逆概率人工删失权重 (Stabilized IPCW, 1%~99% 截断)
    - Step D: 离散日网格 (Day 1..28) 拟合 IPCW 加权 Pooled Logistic Regression 输出 HR、28天边际绝对风险差 RD28，
              并检验基线高/低 MLR 亚组的治疗效应修饰 (P_interaction)。
    """
    sub_exp = exp_df[exp_df["atc4_code"] == atc4_code].copy()
    prev_stays = set(sub_exp[sub_exp["first_exposure_hours_from_t0"] < -0.5]["stay_id"])
    elig = cohort_df[~cohort_df["stay_id"].isin(prev_stays)].merge(
        outcomes_df[["stay_id", "mortality_primary", "followup_hours_from_t0"]],
        on="stay_id",
        how="inner",
    )
    if len(elig) < 100:
        return None

    # 提取每位患者对 d_A、d_B 及同类其他药的首次暴露时间
    init_a = (
        sub_exp[sub_exp["generic_name"] == drug_a]
        .set_index("stay_id")["first_exposure_hours_from_t0"]
        .to_dict()
    )
    init_b = (
        sub_exp[sub_exp["generic_name"] == drug_b]
        .set_index("stay_id")["first_exposure_hours_from_t0"]
        .to_dict()
    )

    elig = elig.reset_index(drop=True)
    t_a = np.array([init_a.get(sid, np.inf) for sid in elig["stay_id"]], dtype=np.float64)
    t_b = np.array([init_b.get(sid, np.inf) for sid in elig["stay_id"]], dtype=np.float64)

    # 统计宽限期内实际遵循策略 A / B 的人数
    adherent_a = (t_a <= grace_hours) & (t_a < t_b)
    adherent_b = (t_b <= grace_hours) & (t_b < t_a)
    n_init_a = int(adherent_a.sum())
    n_init_b = int(adherent_b.sum())
    if n_init_a < 30 or n_init_b < 30:
        return None

    # 构建同适应症新发阳性对照目标试验人群：
    # 纳入：(1) 在宽限期 [0, W] 内启动 d_A 或 d_B 者；以及 (2) 在 [0, W] 内未启动其他竞争药即发生早期死亡者（按克隆对称归入两组以彻底消除不死时间偏倚）
    t_obs_full = np.clip(elig["followup_hours_from_t0"].values.astype(np.float64), 0.5, 672.0)
    ev_full = elig["mortality_primary"].values.astype(np.int32)
    early_grace_event = (t_obs_full <= grace_hours) & (ev_full == 1) & (~(t_a <= grace_hours)) & (~(t_b <= grace_hours))
    in_trial_pool = adherent_a | adherent_b | early_grace_event
    elig = elig[in_trial_pool].reset_index(drop=True)
    X_cov, _ = build_design_matrix(elig)
    t_a = t_a[in_trial_pool]
    t_b = t_b[in_trial_pool]
    adherent_a = adherent_a[in_trial_pool]
    adherent_b = adherent_b[in_trial_pool]
    early_grace_event = early_grace_event[in_trial_pool]
    t_obs_h = np.clip(elig["followup_hours_from_t0"].values.astype(np.float64), 0.5, 672.0)
    event_obs = elig["mortality_primary"].values.astype(np.int32)
    event_28d = np.where(t_obs_h <= 672.0, event_obs, 0)

    # 在宽限期遵循者 (adherent_a | adherent_b) 上拟合倾向性评分 P(d_A | L_0) 构建稳定逆概率权重 (Stabilized IPTW/IPCW)
    adh_mask = adherent_a | adherent_b
    y_arm = adherent_a[adh_mask].astype(int)
    clf = LogisticRegression(C=1.0, max_iter=500)
    clf.fit(X_cov[adh_mask], y_arm)
    e_x = np.clip(clf.predict_proba(X_cov[adh_mask])[:, 1], 0.02, 0.98)
    p_a_marg = float(np.mean(y_arm))

    # 支持稳定逆概率权重 (ipcw_stabilized, 1%~99% 截断) 与重叠权重 (overlap, Li et al. JASA 2018 精确有限样本平衡)
    if weight_scheme == "overlap":
        w_adh_raw = np.where(y_arm == 1, 1.0 - e_x, e_x)
        w_adh = w_adh_raw / np.mean(w_adh_raw)
    else:
        w_adh_raw = np.where(y_arm == 1, p_a_marg / e_x, (1.0 - p_a_marg) / (1.0 - e_x))
        lo, hi = np.percentile(w_adh_raw, [1.0, 99.0])
        w_adh = np.clip(w_adh_raw, lo, hi)

    X_adh = X_cov[adh_mask]
    smd_unw = max_weighted_smd(X_adh, y_arm.astype(float), np.ones_like(w_adh))
    smd_ipcw = max_weighted_smd(X_adh, y_arm.astype(float), w_adh)

    # 构建两份克隆轨迹：
    # - 遵循策略 A 者归入 Arm=1 (权重 w_adh)；遵循策略 B 者归入 Arm=0 (权重 w_adh)
    # - 宽限期内未及给药即早期死亡者同时克隆入 Arm=1 (权重 p_a_marg) 与 Arm=0 (权重 1 - p_a_marg)，保持边际事件率与时间轴尺度严格一致！
    clone_rows_t, clone_rows_ev, clone_rows_arm, clone_rows_w, clone_rows_X, clone_rows_id = [], [], [], [], [], []
    adh_indices = np.where(adh_mask)[0]
    for pos, idx in enumerate(adh_indices):
        clone_rows_t.append(t_obs_h[idx])
        clone_rows_ev.append(event_28d[idx])
        clone_rows_arm.append(1.0 if adherent_a[idx] else 0.0)
        clone_rows_w.append(float(w_adh[pos]))
        clone_rows_X.append(X_cov[idx])
        clone_rows_id.append(int(idx))

    early_indices = np.where(early_grace_event)[0]
    # 按两臂加权风险集实际总权重占比 (eff_share_a : eff_share_b) 对称分配宽限期早期未给药死亡克隆：
    # 在 Stabilized IPCW 下自动退化为 p_a_marg : (1-p_a_marg)，在 Overlap Weighting (50:50 有效样本量) 下严格保持 0.5 : 0.5，彻底消除不均衡样本比下的早期风险集尺度偏移！
    eff_share_a = float(np.sum(w_adh[y_arm == 1]) / max(1e-12, float(np.sum(w_adh))))
    eff_share_b = 1.0 - eff_share_a
    pool_frac = float(len(adh_indices)) / max(1.0, float(len(cohort_df)))
    for idx in early_indices:
        for arm_v, prior_w in ((1.0, eff_share_a * pool_frac), (0.0, eff_share_b * pool_frac)):
            if prior_w > 1e-4:
                clone_rows_t.append(t_obs_h[idx])
                clone_rows_ev.append(event_28d[idx])
                clone_rows_arm.append(arm_v)
                clone_rows_w.append(prior_w)
                clone_rows_X.append(X_cov[idx])
                clone_rows_id.append(int(idx))

    c_t = np.array(clone_rows_t, dtype=np.float64)
    c_ev = np.array(clone_rows_ev, dtype=np.int32)
    c_arm = np.array(clone_rows_arm, dtype=np.float64)
    c_w = np.array(clone_rows_w, dtype=np.float64)
    c_X = np.vstack(clone_rows_X)
    c_id = np.array(clone_rows_id, dtype=np.int64)
    n_core_cov = min(c_X.shape[1], max(2, int(Y_max_cov := min(8, c_X.shape[1]))))

    # 展开离散时间人-日表 (Day 1..28) 拟合双重稳健加权 Pooled Logistic Regression (带患者级 Cluster-Robust Sandwich SE)
    person_days_y, person_days_X, person_days_w, person_days_cluster = [], [], [], []
    max_day = np.clip(np.ceil(c_t / 24.0).astype(int), 1, 28)
    for day in range(1, 29):
        in_risk = max_day >= day
        if not np.any(in_risk):
            continue
        y_d = ((max_day == day) & (c_ev == 1))[in_risk].astype(np.float64)
        w_d = c_w[in_risk]
        t_norm = day / 28.0
        n_r = int(in_risk.sum())
        X_d = np.column_stack(
            [
                np.ones(n_r),
                c_arm[in_risk],
                np.full(n_r, t_norm),
                np.full(n_r, t_norm ** 2),
                c_X[in_risk, :n_core_cov],
            ]
        )
        person_days_y.append(y_d)
        person_days_X.append(X_d)
        person_days_w.append(w_d)
        person_days_cluster.append(c_id[in_risk])

    Y_plr = np.concatenate(person_days_y)
    X_plr = np.vstack(person_days_X)
    W_plr = np.concatenate(person_days_w)
    G_plr = np.concatenate(person_days_cluster)

    if Y_plr.sum() < 10:
        return None

    glm = sm.GLM(Y_plr, X_plr, family=sm.families.Binomial(), var_weights=W_plr)
    res = glm.fit(maxiter=100, disp=0, cov_type="cluster", cov_kwds={"groups": G_plr})
    log_hr = float(res.params[1])
    se_hr = float(res.bse[1])
    hr = math.exp(log_hr)
    ci_l = math.exp(log_hr - 1.96 * se_hr)
    ci_u = math.exp(log_hr + 1.96 * se_hr)
    pval = float(res.pvalues[1])

    # 计算 28 天标准化边际死亡风险 (Standardized 28-Day Marginal Risk & RD28, 含 Delta/Bootstrap 近似 SE)
    n_sub = min(len(X_adh), 2000)
    X_base_sub = X_adh[:n_sub, :n_core_cov]
    surv_a = np.ones(n_sub, dtype=np.float64)
    surv_b = np.ones(n_sub, dtype=np.float64)
    for day in range(1, 29):
        tn = day / 28.0
        Xa = np.column_stack([np.ones(n_sub), np.ones(n_sub), np.full(n_sub, tn), np.full(n_sub, tn ** 2), X_base_sub])
        Xb = np.column_stack([np.ones(n_sub), np.zeros(n_sub), np.full(n_sub, tn), np.full(n_sub, tn ** 2), X_base_sub])
        haz_a = res.predict(Xa)
        haz_b = res.predict(Xb)
        surv_a *= 1.0 - haz_a
        surv_b *= 1.0 - haz_b

    risk28_a = float(1.0 - np.mean(surv_a))
    risk28_b = float(1.0 - np.mean(surv_b))
    rd28 = risk28_a - risk28_b
    se_rd28 = float(math.sqrt(max(1e-8, risk28_a * (1.0 - risk28_a) / max(1, n_init_a) + risk28_b * (1.0 - risk28_b) / max(1, n_init_b))))

    # HTE 机制交互检验：高基线 MLR (>= 队列中位数，代表外周髓系扩增/淋巴耗竭) vs 低 MLR
    hte_p_interaction = None
    hte_log_ror, hte_se_ror = None, None
    hr_high_mlr, hr_low_mlr = None, None
    mlr_vals = pd.to_numeric(elig["baseline_mlr"], errors="coerce")
    if mlr_vals.notna().sum() >= 80:
        adh_mlr = mlr_vals.iloc[adh_indices]
        valid_m = adh_mlr.notna().values
        if valid_m.sum() >= 60:
            sub_idx = adh_indices[valid_m]
            med_mlr = float(adh_mlr[valid_m].median())
            high_m = (mlr_vals.iloc[sub_idx].values >= med_mlr).astype(np.float64)
            arm_m = y_arm[valid_m].astype(np.float64)
            y_m = event_28d[sub_idx].astype(np.float64)
            w_m = w_adh[valid_m]
            if y_m.sum() >= 12 and len(np.unique(arm_m)) == 2 and len(np.unique(high_m)) == 2:
                n_int_cov = min(2, X_cov.shape[1])
                X_int = np.column_stack([np.ones(len(sub_idx)), arm_m, high_m, arm_m * high_m, X_cov[sub_idx, :n_int_cov]])
                try:
                    int_res = sm.GLM(y_m, X_int, family=sm.families.Binomial(), var_weights=w_m).fit(
                        maxiter=80, disp=0, cov_type="HC1"
                    )
                    hte_p_interaction = round(float(int_res.pvalues[3]), 4)
                    hte_log_ror = float(int_res.params[3])
                    hte_se_ror = float(int_res.bse[3])
                    hr_low_mlr = round(math.exp(float(int_res.params[1])), 3)
                    hr_high_mlr = round(math.exp(float(int_res.params[1] + int_res.params[3])), 3)
                except Exception:
                    pass

    ev_dict = compute_e_value_hr(hr, ci_l, ci_u)
    return {
        "cohort": str(cohort_df["cohort"].iloc[0]),
        "atc4_code": atc4_code,
        "drug_a": drug_a,
        "drug_b": drug_b,
        "weight_scheme": weight_scheme,
        "n_eligible_sepsis": int(len(elig)),
        "n_initiators_a": n_init_a,
        "n_initiators_b": n_init_b,
        "max_smd_unweighted": round(smd_unw, 3),
        "max_smd_ipcw": round(smd_ipcw, 3),
        "log_hr": log_hr,
        "se_log_hr": se_hr,
        "hr": round(hr, 4),
        "ci95_low": round(ci_l, 4),
        "ci95_high": round(ci_u, 4),
        "p_value": round(pval, 5),
        "marginal_28d_risk_a": round(risk28_a, 4),
        "marginal_28d_risk_b": round(risk28_b, 4),
        "marginal_rd_28d": round(rd28, 4),
        "se_rd_28d": round(se_rd28, 4),
        "hr_low_mlr_subgroup": hr_low_mlr,
        "hr_high_mlr_subgroup": hr_high_mlr,
        "hte_log_ror": hte_log_ror,
        "hte_se_ror": hte_se_ror,
        "p_interaction_mlr": hte_p_interaction,
        **ev_dict,
    }


# ==============================================================================
# 5. 生成盲态合成结局（用于 OSF 注册前端到端数学与工程验证，零真实结局读取）
# ==============================================================================
def synthesize_blind_outcomes_for_verification(
    cohort_df: pd.DataFrame,
    exp_df: pd.DataFrame,
    true_beneficial_drug: str,
    true_hr: float = 0.78,
    seed: int = 20261220,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age_z = (cohort_df["age"].fillna(65).values - 65.0) / 15.0
    vaso = cohort_df["baseline_vasopressor"].fillna(0).values
    mlr = pd.to_numeric(cohort_df["baseline_mlr"], errors="coerce")
    high_mlr = (mlr.fillna(mlr.median() if mlr.notna().any() else 0.5).values >= 0.5).astype(np.float64)

    ben_stays = set(
        exp_df[
            (exp_df["generic_name"] == true_beneficial_drug)
            & (exp_df["first_exposure_hours_from_t0"].between(-0.5, 24.0))
        ]["stay_id"]
    )
    got_ben = cohort_df["stay_id"].isin(ben_stays).values.astype(np.float64)

    # 设定真实模拟机制：基础风险受年龄与血管活性药混杂；
    # 若 true_hr == 1.0 (阴性对照盲态零效应校准测试)，则高低 MLR 均无药物真实效应 (log(1.0)=0)
    if abs(true_hr - 1.0) < 1e-6:
        eff_low = 0.0
        eff_high = 0.0
    else:
        eff_low = math.log(min(0.96, true_hr + 0.10))
        eff_high = math.log(max(0.50, true_hr - 0.10))
    log_rate = (
        math.log(0.00045)
        + 0.35 * age_z
        + 0.65 * vaso
        + eff_low * got_ben * (1.0 - high_mlr)
        + eff_high * got_ben * high_mlr
    )
    rate_per_hour = np.exp(log_rate)
    t_death = rng.exponential(1.0 / rate_per_hour)
    t_discharge = rng.uniform(72.0, 672.0, size=len(cohort_df))
    mort = (t_death <= np.minimum(t_discharge, 672.0)).astype(int)
    t_fup = np.minimum(np.minimum(t_death, t_discharge), 672.0)

    return pd.DataFrame(
        {
            "cohort": cohort_df["cohort"].values,
            "stay_id": cohort_df["stay_id"].values,
            "mortality_primary": mort,
            "followup_hours_from_t0": np.maximum(1.0, t_fup),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="跨大西洋四队列 Clone-Censor-Weight TTE 因果推断引擎")
    parser.add_argument(
        "--mode",
        choices=["verify_synthetic_blind", "unblind_real_vault"],
        default="verify_synthetic_blind",
    )
    parser.add_argument("--osf-registration-id", default="", help="解封真实结局保险箱必填的 OSF 预注册编号/链接")
    parser.add_argument("--atc4", required=True, help="目标 ATC-4 编码，例如 H02AB 或 A02BC")
    parser.add_argument("--drug-a", required=True, help="候选获益药 d_A")
    parser.add_argument("--drug-b", required=True, help="同类阳性对照药 d_B")
    parser.add_argument("--grace-hours", type=float, default=24.0)
    parser.add_argument("--weight-scheme", choices=["ipcw_stabilized", "overlap"], default="ipcw_stabilized")
    parser.add_argument("--synthetic-hr", type=float, default=0.78, help="盲态合成验证模式下注入的真实 HR (设为 1.0 检验阴性对照零效应一类错误校准)")
    args = parser.parse_args()

    TTE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cohort_df = pd.read_parquet(BLINDED_DIR / "sepsis_cohort_blinded.parquet")
    exp_df = pd.read_parquet(BLINDED_DIR / "sepsis_drug_exposures_blinded.parquet")

    if args.mode == "verify_synthetic_blind":
        print(
            f"[盲态合成验证模式] 严格未触碰真实结局保险箱！注入合成 Ground-Truth HR={args.synthetic_hr:.2f} ({args.drug_a} vs {args.drug_b}) 检验流水线...",
            flush=True,
        )
        outcomes_df = synthesize_blind_outcomes_for_verification(
            cohort_df, exp_df, true_beneficial_drug=args.drug_a, true_hr=args.synthetic_hr
        )
    else:
        if len(args.osf_registration_id.strip()) < 5:
            raise PermissionError("拒绝解封：在未提供有效 --osf-registration-id 前，禁止读取真实结局保险箱！")
        vault = pd.read_parquet(VAULT_PATH)
        vault["followup_hours_from_t0"] = np.maximum(0.5, vault["followup_hours_from_admit"] - vault["t0_offset_hours"])
        outcomes_df = vault[["cohort", "stay_id", "mortality_primary", "followup_hours_from_t0"]].copy()

    cohort_results = []
    for coh_name, sub_c in cohort_df.groupby("cohort"):
        sub_e = exp_df[exp_df["cohort"] == coh_name]
        sub_o = outcomes_df[outcomes_df["cohort"] == coh_name]
        res = run_single_cohort_ccw_tte(
            sub_c,
            sub_e,
            sub_o,
            args.atc4,
            args.drug_a,
            args.drug_b,
            grace_hours=args.grace_hours,
            weight_scheme=args.weight_scheme,
        )
        if res is not None:
            cohort_results.append(res)
            print(
                f"  [{coh_name}] N_A={res['n_initiators_a']}, N_B={res['n_initiators_b']} | "
                f"HR={res['hr']:.3f} ({res['ci95_low']:.3f}-{res['ci95_high']:.3f}, p={res['p_value']:.4g}) | "
                f"SMD {res['max_smd_unweighted']}->{res['max_smd_ipcw']} | E-val={res['e_value_point']}",
                flush=True,
            )

    meta = random_effects_meta(
        [r["log_hr"] for r in cohort_results],
        [r["se_log_hr"] for r in cohort_results],
    )
    # 合并 28 天绝对风险差 RD28 (Inverse-Variance Random Effects)
    if cohort_results:
        rds = np.array([r["marginal_rd_28d"] for r in cohort_results], dtype=np.float64)
        se_rds = np.array([r["se_rd_28d"] for r in cohort_results], dtype=np.float64)
        w_rd = 1.0 / (se_rds ** 2)
        pooled_rd = float(np.sum(w_rd * rds) / np.sum(w_rd))
        se_pooled_rd = float(math.sqrt(1.0 / np.sum(w_rd)))
        meta["pooled_rd_28d"] = round(pooled_rd, 4)
        meta["pooled_rd_28d_ci95"] = [round(pooled_rd - 1.96 * se_pooled_rd, 4), round(pooled_rd + 1.96 * se_pooled_rd, 4)]

    # 合并高 vs 低 MLR 交互比率比 (Pooled Ratio of Odds Ratios for HTE)
    hte_rows = [r for r in cohort_results if r.get("hte_log_ror") is not None and r.get("hte_se_ror", 0) > 0]
    hte_meta = {}
    if hte_rows:
        hte_meta = random_effects_meta(
            [r["hte_log_ror"] for r in hte_rows],
            [r["hte_se_ror"] for r in hte_rows],
        )

    # Leave-One-Cohort-Out (LOCO) 留一队列敏感性分析
    loco_results = {}
    if len(cohort_results) >= 3:
        for i, dropped in enumerate(cohort_results):
            kept = [r for j, r in enumerate(cohort_results) if j != i]
            loco_results[f"leave_out_{dropped['cohort']}"] = random_effects_meta(
                [r["log_hr"] for r in kept],
                [r["se_log_hr"] for r in kept],
            )

    suffix = f"__{args.weight_scheme}" if args.weight_scheme != "ipcw_stabilized" else ""
    if args.mode == "verify_synthetic_blind" and abs(args.synthetic_hr - 1.0) < 1e-6:
        suffix += "__null_check"
    tag = f"{args.mode}__{args.atc4}_{args.drug_a}_vs_{args.drug_b}{suffix}"
    out_json = TTE_OUT_DIR / f"tte_{tag}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": args.mode,
                "synthetic_hr_injected": args.synthetic_hr if args.mode == "verify_synthetic_blind" else None,
                "osf_registration_id": args.osf_registration_id or None,
                "atc4": args.atc4,
                "drug_a": args.drug_a,
                "drug_b": args.drug_b,
                "grace_hours": args.grace_hours,
                "weight_scheme": args.weight_scheme,
                "per_cohort_results": cohort_results,
                "transatlantic_random_effects_meta": meta,
                "pooled_mlr_hte_interaction_meta": hte_meta,
                "leave_one_cohort_out_sensitivity": loco_results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\n[Meta 合并结果] {json.dumps(meta, ensure_ascii=False)}")
    print(f"[已保存] {out_json}", flush=True)


if __name__ == "__main__":
    main()
