#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
步骤 4 终极解盲与主分析套件 (Post-OSF Master Unblinding & Multiplicity-Controlled Execution Suite)
安全与学术诚信门控：
  1. 默认 `--verify-lock-status`：仅校验结局保险箱原始字节 SHA-256 指纹与预注册文档锁定值
     (d9050a44c095a26ea65e99cd6468ec6e7ae2e20c31f755a717c297e479368f48) 是否完全一致，绝不读取任何临床结局数据！
  2. 仅当研究者在 Open Science Framework (OSF) 完成 01_OSF_Preregistration_Protocol_EN.md 提交后，
     显式传入 `--unblind-after-osf --osf-registration-id <OSF_ID_OR_URL>`，本脚本才解封真实结局，
     批量运行全部 11 项锁定目标试验 (P1-P3, S1-S5, NC1-NC3) 的主分析 (24h, IPCW + Overlap) 及敏感性分析 (12h / 48h)，
     自动完成 Holm-Bonferroni FWER 与 Benjamini-Hochberg FDR 多重假设校正并导出论文主表。
"""

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
VAULT_PATH = PROJECT_DIR / "outputs/clinical_sealed_outcomes/.outcomes_vault_do_not_unblind_before_osf.parquet"
LOCKED_TABLE_CSV = PROJECT_DIR / "outputs/triangulation/osf_locked_target_trials_table.csv"
BLINDED_DIR = PROJECT_DIR / "outputs/clinical_blinded"
TTE_OUT_DIR = PROJECT_DIR / "outputs/tte_results"

EXPECTED_VAULT_SHA256 = "d9050a44c095a26ea65e99cd6468ec6e7ae2e20c31f755a717c297e479368f48"
EXPECTED_VAULT_BYTES = 516678


def compute_raw_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [round(float(x), 6) for x in adj]


def benjamini_hochberg(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)[::-1]
    adj = np.zeros(m, dtype=np.float64)
    running_min = 1.0
    for inv_rank, idx in enumerate(order):
        rank_1based = m - inv_rank
        val = min(1.0, pvals[idx] * m / rank_1based)
        running_min = min(running_min, val)
        adj[idx] = running_min
    return [round(float(x), 6) for x in adj]


def main() -> None:
    parser = argparse.ArgumentParser(description="OSF 预注册后密码学校验与 11 项锁定目标试验一键解盲主控套件")
    parser.add_argument("--verify-lock-status", action="store_true", help="仅做未解盲密码学指纹核验（不读取任何结局列）")
    parser.add_argument("--unblind-after-osf", action="store_true", help="确认已完成 OSF 预注册并正式解盲执行全部 11 项试验")
    parser.add_argument("--osf-registration-id", default="", help="OSF 预注册公开 DOI 或注册编号（例如 osf.io/abcde）")
    args = parser.parse_args()

    if not VAULT_PATH.exists():
        raise FileNotFoundError(f"未找到封存结局保险箱: {VAULT_PATH}")
    if not LOCKED_TABLE_CSV.exists():
        raise FileNotFoundError(f"未找到锁定目标试验表: {LOCKED_TABLE_CSV}")

    actual_sha = compute_raw_sha256(VAULT_PATH)
    actual_bytes = VAULT_PATH.stat().st_size
    locked_df = pd.read_csv(LOCKED_TABLE_CSV)

    if actual_sha != EXPECTED_VAULT_SHA256 or actual_bytes != EXPECTED_VAULT_BYTES:
        raise RuntimeError(
            f"严重警告：结局保险箱指纹不匹配！预期 {EXPECTED_VAULT_SHA256} ({EXPECTED_VAULT_BYTES}B)，"
            f"实际 {actual_sha} ({actual_bytes}B)"
        )

    if args.verify_lock_status or not args.unblind_after_osf:
        status = {
            "vault_sealed_and_intact": True,
            "outcome_unblinded": False,
            "vault_sha256_verified": actual_sha,
            "vault_size_bytes_verified": actual_bytes,
            "n_locked_trials_ready": int(len(locked_df)),
            "locked_tiers_breakdown": locked_df["osf_prespecified_tier"].tolist(),
            "how_to_unblind_after_osf": (
                'D:\\miniconda3\\envs\\cellgemma\\python.exe "H:\\Google Drive\\1.Research\\01_CellGemma_Sepsis_Repurposing\\09_execute_unblinded_osf_suite.py" '
                '--unblind-after-osf --osf-registration-id "https://osf.io/<YOUR_OSF_ID>"'
            ),
        }
        print("================ OSF 预注册前封存状态密码学核验通过 ================")
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return

    osf_id = args.osf_registration_id.strip()
    if len(osf_id) < 6 or "YOUR_OSF_ID" in osf_id.upper() or "PLACEHOLDER" in osf_id.upper():
        raise PermissionError("拒绝解盲：必须提供真实有效的 OSF 预注册编号或 URL (--osf-registration-id)！")

    tte_mod = import_module("07_clone_censor_weight_tte")
    TTE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    cohort_df = pd.read_parquet(BLINDED_DIR / "sepsis_cohort_blinded.parquet")
    exp_df = pd.read_parquet(BLINDED_DIR / "sepsis_drug_exposures_blinded.parquet")
    vault = pd.read_parquet(VAULT_PATH)
    vault["followup_hours_from_t0"] = np.maximum(0.5, vault["followup_hours_from_admit"] - vault["t0_offset_hours"])
    outcomes_df = vault[["cohort", "stay_id", "mortality_primary", "followup_hours_from_t0"]].copy()

    master_rows: List[Dict] = []
    full_details: Dict[str, Dict] = {}

    for _, row in locked_df.iterrows():
        tier = str(row["osf_prespecified_tier"])
        atc = str(row["atc4_code"])
        dA = str(row["drug_a_beneficial"])
        dB = str(row["drug_b_comparator"])
        pref_scheme = "overlap" if "overlap" in str(row["prespecified_weight_scheme"]) else "ipcw_stabilized"

        trial_runs = {}
        for scheme in ["ipcw_stabilized", "overlap"]:
            coh_res = []
            for coh_name, sub_c in cohort_df.groupby("cohort"):
                sub_e = exp_df[exp_df["cohort"] == coh_name]
                sub_o = outcomes_df[outcomes_df["cohort"] == coh_name]
                r = tte_mod.run_single_cohort_ccw_tte(
                    sub_c, sub_e, sub_o, atc, dA, dB, grace_hours=24.0, weight_scheme=scheme
                )
                if r is not None:
                    coh_res.append(r)
            meta = tte_mod.random_effects_meta([x["log_hr"] for x in coh_res], [x["se_log_hr"] for x in coh_res])
            if coh_res:
                rds = np.array([x["marginal_rd_28d"] for x in coh_res], dtype=np.float64)
                se_rds = np.array([x["se_rd_28d"] for x in coh_res], dtype=np.float64)
                w_rd = 1.0 / (se_rds ** 2)
                pooled_rd = float(np.sum(w_rd * rds) / np.sum(w_rd))
                se_pooled_rd = float(math.sqrt(1.0 / np.sum(w_rd)))
                meta["pooled_rd_28d"] = round(pooled_rd, 4)
                meta["pooled_rd_28d_ci95"] = [
                    round(pooled_rd - 1.96 * se_pooled_rd, 4),
                    round(pooled_rd + 1.96 * se_pooled_rd, 4),
                ]
            hte_rows = [x for x in coh_res if x.get("hte_log_ror") is not None and x.get("hte_se_ror", 0) > 0]
            hte_meta = (
                tte_mod.random_effects_meta([x["hte_log_ror"] for x in hte_rows], [x["hte_se_ror"] for x in hte_rows])
                if hte_rows
                else {}
            )
            loco = {}
            if len(coh_res) >= 3:
                for i_drop, dropped in enumerate(coh_res):
                    kept = [x for j_k, x in enumerate(coh_res) if j_k != i_drop]
                    loco[f"leave_out_{dropped['cohort']}"] = tte_mod.random_effects_meta(
                        [x["log_hr"] for x in kept], [x["se_log_hr"] for x in kept]
                    )
            max_post_smd = max([x["max_smd_ipcw"] for x in coh_res], default=float("nan"))
            trial_runs[scheme] = {
                "per_cohort": coh_res,
                "meta": meta,
                "hte_mlr_meta": hte_meta,
                "loco_sensitivity": loco,
                "max_post_smd": max_post_smd,
                "total_n_init_a": int(sum(x["n_initiators_a"] for x in coh_res)),
                "total_n_init_b": int(sum(x["n_initiators_b"] for x in coh_res)),
            }

        # 按预注册自适应平衡门控选择主报告估计量：若 ipcw_stabilized 任一队列残余 SMD > 0.10 或预设共主估计量含 overlap，则采用满足 SMD < 0.10 的 overlap
        chosen_scheme = pref_scheme
        if trial_runs["ipcw_stabilized"]["max_post_smd"] > 0.10 and trial_runs["overlap"]["max_post_smd"] <= 0.10:
            chosen_scheme = "overlap"

        # 对 Tier1 主假说同步运行 12h 与 48h 宽限期敏感性分析
        grace_sens = {}
        if tier.startswith("Tier1_"):
            for gh in [12.0, 48.0]:
                coh_g = []
                for coh_name, sub_c in cohort_df.groupby("cohort"):
                    r = tte_mod.run_single_cohort_ccw_tte(
                        sub_c,
                        exp_df[exp_df["cohort"] == coh_name],
                        outcomes_df[outcomes_df["cohort"] == coh_name],
                        atc,
                        dA,
                        dB,
                        grace_hours=gh,
                        weight_scheme=chosen_scheme,
                    )
                    if r is not None:
                        coh_g.append(r)
                grace_sens[f"grace_{int(gh)}h"] = tte_mod.random_effects_meta(
                    [x["log_hr"] for x in coh_g], [x["se_log_hr"] for x in coh_g]
                )

        chosen_meta = trial_runs[chosen_scheme]["meta"]
        chosen_hte = trial_runs[chosen_scheme]["hte_mlr_meta"]
        chosen_loco = trial_runs[chosen_scheme]["loco_sensitivity"]
        alt_scheme = "overlap" if chosen_scheme == "ipcw_stabilized" else "ipcw_stabilized"
        alt_meta = trial_runs[alt_scheme]["meta"]
        loco_all_lt1 = bool(chosen_loco) and all(v.get("pooled_hr", 99.0) < 1.0 for v in chosen_loco.values())

        master_rows.append(
            {
                "osf_tier": tier,
                "atc4_code": atc,
                "drug_a": dA,
                "drug_b": dB,
                "delta_prs": row["delta_prs"],
                "primary_estimator_used": chosen_scheme,
                "n_cohorts_contributing": chosen_meta.get("n_cohorts", 0),
                "total_initiators_a": trial_runs[chosen_scheme]["total_n_init_a"],
                "total_initiators_b": trial_runs[chosen_scheme]["total_n_init_b"],
                "max_post_weight_smd": round(float(trial_runs[chosen_scheme]["max_post_smd"]), 3),
                "pooled_hr": chosen_meta.get("pooled_hr"),
                "ci95_low": chosen_meta.get("ci95_low"),
                "ci95_high": chosen_meta.get("ci95_high"),
                "raw_p_value": chosen_meta.get("p_value"),
                "pooled_rd_28d": chosen_meta.get("pooled_rd_28d"),
                "pooled_rd_28d_ci95": chosen_meta.get("pooled_rd_28d_ci95"),
                "I2_pct": chosen_meta.get("I2_pct"),
                "e_value_point": chosen_meta.get("e_value_point"),
                "e_value_ci": chosen_meta.get("e_value_ci"),
                "loco_consistent_lt1": loco_all_lt1,
                "hte_mlr_ror": chosen_hte.get("pooled_hr") if chosen_hte else None,
                "hte_mlr_p": chosen_hte.get("p_value") if chosen_hte else None,
                "alt_estimator_hr": alt_meta.get("pooled_hr"),
                "alt_estimator_p": alt_meta.get("p_value"),
                "alt_estimator_max_smd": round(float(trial_runs[alt_scheme]["max_post_smd"]), 3),
            }
        )
        full_details[tier] = {
            "osf_registration_id": osf_id,
            "chosen_primary_scheme": chosen_scheme,
            "runs_24h": trial_runs,
            "grace_window_sensitivity": grace_sens,
        }

    res_df = pd.DataFrame(master_rows)
    res_df["multiplicity_adjusted_p"] = np.nan

    t1_mask = res_df["osf_tier"].str.startswith("Tier1_")
    if t1_mask.any():
        res_df.loc[t1_mask, "multiplicity_adjusted_p"] = holm_bonferroni(res_df.loc[t1_mask, "raw_p_value"].tolist())

    t2_mask = res_df["osf_tier"].str.startswith("Tier2")
    if t2_mask.any():
        res_df.loc[t2_mask, "multiplicity_adjusted_p"] = benjamini_hochberg(res_df.loc[t2_mask, "raw_p_value"].tolist())

    out_csv = TTE_OUT_DIR / "UNBLINDED_OSF_MASTER_RESULTS.csv"
    out_json = TTE_OUT_DIR / "UNBLINDED_OSF_MASTER_RESULTS.json"
    res_df.to_csv(out_csv, index=False)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "osf_registration_id": osf_id,
                "unblinded_timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "verified_vault_sha256": actual_sha,
                "summary_table": res_df.to_dict(orient="records"),
                "detailed_cohort_and_sensitivity_results": full_details,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[解盲主分析完成] 已导出: {out_csv} 与 {out_json}")


if __name__ == "__main__":
    main()
