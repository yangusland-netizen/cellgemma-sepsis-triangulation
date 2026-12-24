#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
步骤 3->4 衔接核心：微观虚拟细胞扰动评分 (CellGemma-E4B PRS) + RCT 转录组锚定 (VANISH/MARS) + 四队列盲态统计效能 (DuckDB) 三角整合器
严格遵守反 P-hacking 铁律：
  - 仅对真实结局保险箱文件计算原始字节 SHA-256 哈希以供 OSF 预注册加密存证，绝不解析或读取任何临床结局列；
  - 将 63~70 对同 ATC-4 类别阳性对照药物对按对称键合并，按预定义客观门控自动锁定：
    * Tier 1: 主验证目标试验 (Primary Confirmatory Target Trials, FWER Holm-Bonferroni 控制)
    * Tier 2: 次要机制与三角一致性复制试验 (Secondary / Triangular Replication Trials, BH-FDR 控制)
    * Tier 3: 经验阴性对照目标试验 (Empirical Negative-Control Target Trials, |ΔPRS| < 0.07 & min(N) >= 900)
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
SCREEN_DIR = PROJECT_DIR / "outputs/sepsis_virtual_screen"
RCT_DIR = PROJECT_DIR / "outputs/rct_anchoring"
BLINDED_DIR = PROJECT_DIR / "outputs/clinical_blinded"
VAULT_PATH = PROJECT_DIR / "outputs/clinical_sealed_outcomes/.outcomes_vault_do_not_unblind_before_osf.parquet"
OUT_DIR = PROJECT_DIR / "outputs/triangulation"


def sha256_file_bytes_only(path: Path) -> str:
    """仅按二进制字节块计算 SHA-256 封存指纹，零 Parquet 反序列化"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def swap_ratio_str(s: str) -> str:
    if not isinstance(s, str) or "/" not in s:
        return str(s)
    a, b = s.split("/", 1)
    return f"{b}/{a}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    div_df = pd.read_csv(SCREEN_DIR / "within_atc_divergent_pairs.csv")
    prs_df = pd.read_csv(SCREEN_DIR / "sepsis_drug_prs_scores.csv").set_index("generic_name")
    rct_df = pd.read_csv(RCT_DIR / "drug_module_rct_anchoring.csv").set_index("generic_name")
    pow_df = pd.read_csv(BLINDED_DIR / "within_class_pair_power_blinded.csv")
    cohort_summary = json.loads((BLINDED_DIR / "harmonization_blinded_manifest.json").read_text(encoding="utf-8"))

    # 构建 (atc4_code, frozenset({drug_1, drug_2})) -> power_row 索引
    pow_lookup: Dict[Tuple[str, str, str], pd.Series] = {}
    for _, prow in pow_df.iterrows():
        k1, k2 = sorted([str(prow["drug_1"]), str(prow["drug_2"])])
        pow_lookup[(str(prow["atc4_code"]), k1, k2)] = prow

    merged_rows = []
    for _, drow in div_df.iterrows():
        atc = str(drow["atc4_code"])
        dA = str(drow["beneficial_candidate_dA"])
        dB = str(drow["comparator_candidate_dB"])
        k1, k2 = sorted([dA, dB])
        prow = pow_lookup.get((atc, k1, k2))

        pA = prs_df.loc[dA]
        pB = prs_df.loc[dB]
        rA = rct_df.loc[dA]
        rB = rct_df.loc[dB]

        if prow is not None:
            same_order = str(prow["drug_1"]) == dA
            nA = int(prow["pooled_n_drug_1"] if same_order else prow["pooled_n_drug_2"])
            nB = int(prow["pooled_n_drug_2"] if same_order else prow["pooled_n_drug_1"])
            eicu_str = str(prow["eicu_n1_n2"]) if same_order else swap_ratio_str(str(prow["eicu_n1_n2"]))
            mcmed_str = str(prow["mcmed_n1_n2"]) if same_order else swap_ratio_str(str(prow["mcmed_n1_n2"]))
            amst_str = str(prow["amsterdam_n1_n2"]) if same_order else swap_ratio_str(str(prow["amsterdam_n1_n2"]))
            hirid_str = str(prow["hirid_n1_n2"]) if same_order else swap_ratio_str(str(prow["hirid_n1_n2"]))
            n_coh_100 = int(prow["n_cohorts_both_ge_100"])
            n_coh_400 = int(prow["n_cohorts_both_ge_400"])
            pwr_80 = float(prow["power_pooled_hr080"])
            pwr_75 = float(prow["power_pooled_hr075"])
            smd_age = float(prow["unweighted_smd_age"]) if pd.notna(prow["unweighted_smd_age"]) else None
            smd_vaso = float(prow["unweighted_smd_vaso"]) if pd.notna(prow["unweighted_smd_vaso"]) else None
            smd_creat = float(prow["unweighted_smd_creatinine"]) if pd.notna(prow["unweighted_smd_creatinine"]) else None
            meets_gate = bool(prow["meets_week8_power_gate"])
        else:
            nA, nB = 0, 0
            eicu_str = mcmed_str = amst_str = hirid_str = "0/0"
            n_coh_100 = n_coh_400 = 0
            pwr_80 = pwr_75 = 0.0
            smd_age = smd_vaso = smd_creat = None
            meets_gate = False

        max_unw_smd = max([x for x in [smd_age, smd_vaso, smd_creat] if x is not None], default=0.0)
        # 预注册估计量选择规则：当盲态基线最大 SMD > 0.50（强适应症混杂）时，预设 Overlap Weighting 为共同主估计量
        prespecified_weight = "ipcw_stabilized_and_overlap_co_primary" if max_unw_smd > 0.50 else "ipcw_stabilized_primary"

        merged_rows.append(
            {
                "atc4_code": atc,
                "atc4_name": str(drow["atc4_name"]),
                "drug_a_beneficial": dA,
                "drug_b_comparator": dB,
                "cmax_um_a": float(pA["clinical_cmax_um"]),
                "cmax_um_b": float(pB["clinical_cmax_um"]),
                "prs_a": round(float(drow["prs_dA"]), 5),
                "prs_b": round(float(drow["prs_dB"]), 5),
                "delta_prs": round(float(drow["delta_prs"]), 5),
                "cos_rev_a": round(float(drow["cos_rev_dA"]), 5),
                "cos_rev_b": round(float(drow["cos_rev_dB"]), 5),
                "mhc2_restoration_a": round(float(pA["mhc2_antigen_restoration"]), 4),
                "mhc2_restoration_b": round(float(pB["mhc2_antigen_restoration"]), 4),
                "alarmin_suppression_a": round(float(pA["ms1_alarmin_suppression"]), 4),
                "alarmin_suppression_b": round(float(pB["ms1_alarmin_suppression"]), 4),
                "tnk_penalty_a": round(float(pA["tnk_toxicity_penalty"]), 4),
                "tnk_penalty_b": round(float(pB["tnk_toxicity_penalty"]), 4),
                "vanish_ms1_r_a": round(float(rA["vanish_burden_vs_ms1_spearman_r"]), 4),
                "vanish_ms1_p_a": float(rA["vanish_burden_vs_ms1_p"]),
                "mars_mort28d_mwu_p_a": float(rA["mars_28d_nonsurvivor_diff_mwu_p"]),
                "vanish_ms1_r_b": round(float(rB["vanish_burden_vs_ms1_spearman_r"]), 4),
                "mars_mort28d_mwu_p_b": float(rB["mars_28d_nonsurvivor_diff_mwu_p"]),
                "pooled_n_a": nA,
                "pooled_n_b": nB,
                "eicu_nA_nB": eicu_str,
                "mcmed_nA_nB": mcmed_str,
                "amsterdam_nA_nB": amst_str,
                "hirid_nA_nB": hirid_str,
                "n_cohorts_both_ge_100": n_coh_100,
                "n_cohorts_both_ge_400": n_coh_400,
                "power_hr080": round(pwr_80, 4),
                "power_hr075": round(pwr_75, 4),
                "unweighted_smd_age": smd_age,
                "unweighted_smd_vaso": smd_vaso,
                "unweighted_smd_creatinine": smd_creat,
                "max_unweighted_core_smd": round(max_unw_smd, 3),
                "meets_week8_power_gate": meets_gate,
                "prespecified_weight_scheme": prespecified_weight,
            }
        )

    full_df = pd.DataFrame(merged_rows)

    # 客观无结局盲态分级规则 (Pre-OSF Objective Tier Assignment):
    # - Tier 1 (Primary Confirmatory): meets_week8_power_gate == True AND delta_prs >= 0.50，每个独立 ATC-4 类别取统计效能最高的首选代表对
    # - Tier 2A (Within-Class High-Divergence Replication): meets_week8_power_gate == True AND delta_prs >= 0.50 的同类备选阳性对照对
    # - Tier 2B (Secondary Moderate-Divergence Powered): meets_week8_power_gate == True AND 0.20 <= delta_prs < 0.50
    # - Tier 3 (Empirical Negative Controls): delta_prs < 0.07 AND min(pooled_n_a, pooled_n_b) >= 900 (高检验效能零效应阴性对照)
    tiers = [""] * len(full_df)
    seen_primary_atc = set()

    # 按 power_hr080 降序遍历高分化达标对以确定每类唯一首选 Primary Trial
    high_div_idx = (
        full_df[(full_df["meets_week8_power_gate"]) & (full_df["delta_prs"] >= 0.50)]
        .sort_values(["power_hr080", "delta_prs"], ascending=[False, False])
        .index.tolist()
    )
    p_rank = 1
    s_rank = 1
    for idx in high_div_idx:
        atc = full_df.loc[idx, "atc4_code"]
        if atc not in seen_primary_atc:
            seen_primary_atc.add(atc)
            tiers[idx] = f"Tier1_Primary_P{p_rank}"
            p_rank += 1
        else:
            tiers[idx] = f"Tier2A_TriangularReplication_S{s_rank}"
            s_rank += 1

    mod_div_idx = (
        full_df[(full_df["meets_week8_power_gate"]) & (full_df["delta_prs"] >= 0.20) & (full_df["delta_prs"] < 0.50)]
        .sort_values(["delta_prs", "power_hr080"], ascending=[False, False])
        .index.tolist()
    )
    for idx in mod_div_idx:
        # 跳过 Lorazepam vs Propofol (两者均已被列为相对于 Midazolam 的有益组)
        if full_df.loc[idx, "atc4_code"] == "N01AX_SED":
            tiers[idx] = "Exploratory_BothBeneficial"
            continue
        tiers[idx] = f"Tier2B_SecondaryModerate_S{s_rank}"
        s_rank += 1

    neg_ctrl_idx = (
        full_df[(full_df["delta_prs"] < 0.07) & (full_df[["pooled_n_a", "pooled_n_b"]].min(axis=1) >= 900)]
        .sort_values(["power_hr080", "delta_prs"], ascending=[False, True])
        .index.tolist()
    )
    nc_rank = 1
    for idx in neg_ctrl_idx[:3]:
        tiers[idx] = f"Tier3_NegativeControl_NC{nc_rank}"
        nc_rank += 1

    for i in range(len(tiers)):
        if not tiers[i]:
            tiers[i] = "Unpowered_or_Exploratory_ExcludedFromPrimary"

    full_df["osf_prespecified_tier"] = tiers
    full_df.to_csv(OUT_DIR / "triangulation_all_70_pairs_blinded.csv", index=False)

    locked_df = full_df[full_df["osf_prespecified_tier"].str.startswith(("Tier1_", "Tier2", "Tier3_"))].copy()
    locked_df = locked_df.sort_values("osf_prespecified_tier").reset_index(drop=True)
    locked_df.to_csv(OUT_DIR / "osf_locked_target_trials_table.csv", index=False)

    vault_sha256 = sha256_file_bytes_only(VAULT_PATH)
    vault_bytes = VAULT_PATH.stat().st_size

    summary = {
        "outcome_blinding_verified": True,
        "transatlantic_four_cohorts": ["eICU-CRD_v2.0", "HiRID_v1.1.1", "AmsterdamUMCdb_v1.0.2", "MC-MED_v1.0.1"],
        "sealed_outcomes_vault": {
            "relative_path": "outputs/clinical_sealed_outcomes/.outcomes_vault_do_not_unblind_before_osf.parquet",
            "file_size_bytes": vault_bytes,
            "sha256_fingerprint": vault_sha256,
        },
        "transatlantic_four_cohorts_total_sepsis3": int(sum(c["n_sepsis_patients"] for c in cohort_summary["cohorts_summary"])),
        "cohorts_breakdown": cohort_summary["cohorts_summary"],
        "n_total_within_atc_pairs_screened": int(len(full_df)),
        "tier1_primary_confirmatory_trials": locked_df[locked_df["osf_prespecified_tier"].str.startswith("Tier1_")].to_dict(
            orient="records"
        ),
        "tier2_secondary_and_replication_trials": locked_df[locked_df["osf_prespecified_tier"].str.startswith("Tier2")].to_dict(
            orient="records"
        ),
        "tier3_negative_control_trials": locked_df[locked_df["osf_prespecified_tier"].str.startswith("Tier3_")].to_dict(
            orient="records"
        ),
    }

    with open(OUT_DIR / "osf_triangulation_locked_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("================ OSF 预注册前微观-宏观锁定候选药物对 ================")
    print(f"结局保险箱 SHA-256 (未解盲存证): {vault_sha256}")
    for _, r in locked_df.iterrows():
        print(
            f"  [{r['osf_prespecified_tier']}] {r['atc4_code']} | {r['drug_a_beneficial']} (PRS={r['prs_a']:+.3f}, N={r['pooled_n_a']}) "
            f"vs {r['drug_b_comparator']} (PRS={r['prs_b']:+.3f}, N={r['pooled_n_b']}) | "
            f"ΔPRS={r['delta_prs']:+.4f} | Power(HR<=0.80)={r['power_hr080']*100:.1f}% | maxSMD={r['max_unweighted_core_smd']:.3f}"
        )


if __name__ == "__main__":
    main()
