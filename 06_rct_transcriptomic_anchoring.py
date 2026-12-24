#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立随机对照临床试验 (VANISH RCT, E-MTAB-7581, N=176) 与大型前瞻性重症脓毒症队列 (MARS, GSE65682, N=802) 转录组机制锚定
验证闭环：
  1. 检验从 GSE167363 单细胞提取的 MS1 免疫麻痹轴 (Alarmins/IL1R2/CD163 - MHC-II) 在真实全血临床队列中：
     - 与 VANISH RCT 中 SRS1 vs SRS2 免疫抑制内型的相关性及 AUROC；
     - 在 VANISH RCT 中与随机化氢化可的松 vs 安慰剂 (Hydrocortisone × Endotype) 28天死亡率的交互效应；
     - 在 MARS (GSE65682, N=479 具完整 28 天随访) 中对 28 天死亡率的独立预后效应 (Logistic / Cox 对数秩检验)。
  2. 读取 CellGemma-E4B 虚拟筛选产出的 Top 同 ATC 类别分化药物对 (d_A vs d_B)，在 VANISH 与 MARS 患者全血转录组中
     计算每例患者的【药物特异性逆转靶标负荷分 (Targetable Module Burden)】，验证候选药 d_A 逆转模块显著富集于高死亡风险的 SRS1 患者。
"""

import gzip
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

PROJECT_DIR = Path(__file__).resolve().parent
OMICS_DIR = PROJECT_DIR / "data/sepsis_omics"
SCREEN_DIR = PROJECT_DIR / "outputs/sepsis_virtual_screen"
OUT_DIR = PROJECT_DIR / "outputs/rct_anchoring"

MS1_UP_GENES = [
    "S100A8", "S100A9", "S100A12", "RETN", "IL1R2", "ALOX5AP",
    "CLU", "CD163", "VCAN", "PLAC8", "MCEMP1", "THBS1", "SOCS3", "ARG1", "MMP8",
]
MHC2_GENES = ["HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1", "CD74", "CIITA"]
TNK_GENES = ["PRF1", "GZMB", "GZMA", "GNLY", "NKG7", "IFNG", "IL7R", "CD3D", "CD3E", "CD247", "ZAP70", "LCK"]


# ==============================================================================
# 1. 加载探针映射并构建基因级标准化表达矩阵 (Gene x Sample, Z-scored across samples)
# ==============================================================================
def load_gpl10558_map() -> Dict[str, str]:
    p = OMICS_DIR / "GPL10558.annot.gz"
    probe2gene: Dict[str, str] = {}
    with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as f:
        header_seen = False
        id_i, sym_i = 0, 2
        for line in f:
            if line.startswith(("#", "!", "^")):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if not header_seen:
                header_seen = True
                if "ID" in parts and "Gene symbol" in parts:
                    id_i = parts.index("ID")
                    sym_i = parts.index("Gene symbol")
                continue
            if len(parts) > max(id_i, sym_i):
                sym = parts[sym_i].split("///")[0].strip().upper()
                if sym and sym != "---":
                    probe2gene[parts[id_i].strip()] = sym
    return probe2gene


def load_vanish_rct() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (gene_expr_df [genes x samples], clinical_meta_df [samples x cols])"""
    print("[VANISH] 读取 E-MTAB-7581 SDRF 临床随机化表与归一化表达矩阵...", flush=True)
    sdrf = pd.read_csv(OMICS_DIR / "E-MTAB-7581.sdrf.txt", sep="\t")
    meta = pd.DataFrame(
        {
            "sample_id": sdrf["Source Name"].astype(str),
            "vasopressor_arm": sdrf["Characteristics[drug1.per.protocol]"].astype(str),
            "steroid_arm": sdrf["Characteristics[drug2.per.protocol]"].astype(str),
            "age": pd.to_numeric(sdrf["Characteristics[age]"], errors="coerce"),
            "sex": sdrf["Characteristics[sex]"].astype(str),
            "apache_ii": pd.to_numeric(sdrf["Characteristics[apache.ii]"], errors="coerce"),
            "mort_28d": (sdrf["Characteristics[outcome.day.28]"].astype(str).str.lower() == "dead").astype(int),
            "srs": pd.to_numeric(sdrf["Characteristics[srs]"], errors="coerce"),
        }
    ).drop_duplicates("sample_id").set_index("sample_id")

    probe2gene = load_gpl10558_map()
    expr = pd.read_csv(OMICS_DIR / "VANISH_norm_data_176_new.txt", sep="\t", index_col=0)
    expr["gene"] = [probe2gene.get(str(idx), "") for idx in expr.index]
    expr = expr[expr["gene"] != ""]
    gene_expr = expr.groupby("gene").mean()
    common_samples = [s for s in meta.index if s in gene_expr.columns]
    gene_expr = gene_expr[common_samples]
    meta = meta.loc[common_samples]
    return gene_expr, meta


def load_mars_gse65682() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """返回 MARS (GSE65682) 的 (gene_expr_df, clinical_meta_df)"""
    print("[MARS] 读取 GSE65682 Series Matrix 与 GPL13667 基因注释...", flush=True)
    p2g_df = pd.read_csv(OMICS_DIR / "GPL13667_probe_map.tsv", sep="\t")
    probe2gene = dict(zip(p2g_df["ID"].astype(str), p2g_df["Gene_Symbol"].astype(str).str.upper()))

    gz_path = OMICS_DIR / "GSE65682_series_matrix.txt.gz"
    char_lines: List[List[str]] = []
    sample_ids: List[str] = []
    table_start_line = 0

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if line.startswith("!Sample_geo_accession"):
                sample_ids = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                char_lines.append([x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                table_start_line = idx + 1
                break

    meta_records = [{"sample_id": sid} for sid in sample_ids]
    for cl in char_lines:
        for i, val in enumerate(cl):
            if i < len(meta_records) and ":" in val:
                k, v = val.split(":", 1)
                meta_records[i][k.strip().lower().replace(" ", "_")] = v.strip()

    meta = pd.DataFrame(meta_records).set_index("sample_id")
    meta["age"] = pd.to_numeric(meta.get("age"), errors="coerce")
    meta["mort_28d"] = pd.to_numeric(meta.get("mortality_event_28days"), errors="coerce")
    meta["time_28d"] = pd.to_numeric(meta.get("time_to_event_28days"), errors="coerce")

    expr = pd.read_csv(
        gz_path,
        sep="\t",
        skiprows=table_start_line,
        comment="!",
        index_col=0,
        low_memory=False,
    )
    expr.index = expr.index.astype(str).str.strip('"')
    expr.columns = [str(c).strip('"') for c in expr.columns]
    expr = expr.apply(pd.to_numeric, errors="coerce")
    expr["gene"] = [probe2gene.get(idx, "") for idx in expr.index]
    expr = expr[expr["gene"] != ""]
    gene_expr = expr.groupby("gene").mean()

    common = [s for s in meta.index if s in gene_expr.columns]
    return gene_expr[common], meta.loc[common]


def zscore_module(gene_expr: pd.DataFrame, genes: List[str]) -> pd.Series:
    present = [g for g in genes if g in gene_expr.index]
    if not present:
        return pd.Series(0.0, index=gene_expr.columns)
    sub = gene_expr.loc[present]
    z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0, 1.0), axis=0)
    return z.mean(axis=0)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v_expr, v_meta = load_vanish_rct()
    m_expr, m_meta = load_mars_gse65682()

    # 1. 计算单细胞导出的 MS1 免疫麻痹轴评分
    v_meta["ms1_up_z"] = zscore_module(v_expr, MS1_UP_GENES)
    v_meta["mhc2_z"] = zscore_module(v_expr, MHC2_GENES)
    v_meta["tnk_z"] = zscore_module(v_expr, TNK_GENES)
    v_meta["ms1_immunoparalysis_score"] = v_meta["ms1_up_z"] - v_meta["mhc2_z"]

    m_meta["ms1_up_z"] = zscore_module(m_expr, MS1_UP_GENES)
    m_meta["mhc2_z"] = zscore_module(m_expr, MHC2_GENES)
    m_meta["tnk_z"] = zscore_module(m_expr, TNK_GENES)
    m_meta["ms1_immunoparalysis_score"] = m_meta["ms1_up_z"] - m_meta["mhc2_z"]

    # 2. VANISH RCT: 验证 MS1 评分与 SRS1 (免疫抑制态, srs==1) 的区分度 + 氢化可的松交互效应
    v_srs = v_meta[v_meta["srs"].isin([1, 2])].copy()
    is_srs1 = (v_srs["srs"] == 1).astype(int)
    auc_srs1 = float(roc_auc_score(is_srs1, v_srs["ms1_immunoparalysis_score"]))
    _, p_mwu_srs = mannwhitneyu(
        v_srs[v_srs["srs"] == 1]["ms1_immunoparalysis_score"],
        v_srs[v_srs["srs"] == 2]["ms1_immunoparalysis_score"],
    )

    # VANISH 中随机分配到 Hydrocortisone vs Placebo 的亚组 (排除 'none')
    v_rct_steroid = v_meta[v_meta["steroid_arm"].isin(["Hydrocortisone", "Placebo"])].copy()
    v_rct_steroid["is_hydro"] = (v_rct_steroid["steroid_arm"] == "Hydrocortisone").astype(float)
    v_rct_steroid["is_srs2"] = (v_rct_steroid["srs"] == 2).astype(float)
    X_int = sm.add_constant(
        pd.DataFrame(
            {
                "hydro": v_rct_steroid["is_hydro"],
                "srs2": v_rct_steroid["is_srs2"],
                "hydro_x_srs2": v_rct_steroid["is_hydro"] * v_rct_steroid["is_srs2"],
            }
        )
    )
    vanish_glm = sm.GLM(v_rct_steroid["mort_28d"], X_int, family=sm.families.Binomial()).fit(disp=0)
    mort_srs2_hydro = float(v_rct_steroid[(v_rct_steroid["srs"] == 2) & (v_rct_steroid["is_hydro"] == 1)]["mort_28d"].mean())
    mort_srs2_plac = float(v_rct_steroid[(v_rct_steroid["srs"] == 2) & (v_rct_steroid["is_hydro"] == 0)]["mort_28d"].mean())
    mort_srs1_hydro = float(v_rct_steroid[(v_rct_steroid["srs"] == 1) & (v_rct_steroid["is_hydro"] == 1)]["mort_28d"].mean())
    mort_srs1_plac = float(v_rct_steroid[(v_rct_steroid["srs"] == 1) & (v_rct_steroid["is_hydro"] == 0)]["mort_28d"].mean())

    # 3. MARS (GSE65682): 验证 MS1 轴与 T/NK 耗竭对 28 天死亡率的独立预后价值
    m_surv = m_meta[m_meta["mort_28d"].isin([0.0, 1.0])].copy()
    m_surv["host_dysregulation_index"] = m_surv["ms1_immunoparalysis_score"] - 0.5 * m_surv["tnk_z"]
    X_mars = sm.add_constant(
        pd.DataFrame(
            {
                "host_dysregulation_index": m_surv["host_dysregulation_index"],
                "age": m_surv["age"].fillna(m_surv["age"].median()),
            }
        )
    )
    mars_glm = sm.GLM(m_surv["mort_28d"], X_mars, family=sm.families.Binomial()).fit(disp=0)
    mars_or = float(np.exp(mars_glm.params["host_dysregulation_index"]))
    mars_p = float(mars_glm.pvalues["host_dysregulation_index"])

    # Mars1 内型富集检验
    m_endo = m_meta[m_meta["endotype_class"].notna() & (m_meta["endotype_class"] != "NA")].copy()
    auc_mars1 = None
    if "Mars1" in m_endo["endotype_class"].values:
        auc_mars1 = float(
            roc_auc_score((m_endo["endotype_class"] == "Mars1").astype(int), m_endo["ms1_immunoparalysis_score"])
        )

    # 4. 锚定 CellGemma-E4B 虚拟筛选药物逆转基因模块 (若已生成 sepsis_drug_prs_scores.csv)
    drug_anchoring_rows = []
    scores_csv = SCREEN_DIR / "sepsis_drug_prs_scores.csv"
    if scores_csv.exists():
        sc_df = pd.read_csv(scores_csv)
        for _, row in sc_df.iterrows():
            up_g = [g for g in str(row["top_up_genes_mono"]).split(";") if g]
            dn_g = [g for g in str(row["top_down_genes_mono"]).split(";") if g]
            # 患者基线“待该药逆转的病理靶负荷” = 该药预测下调基因的基线表达 - 该药预测上调基因的基线表达
            v_burden = zscore_module(v_srs, dn_g) if False else (zscore_module(v_expr[v_srs.index], dn_g) - zscore_module(v_expr[v_srs.index], up_g))
            m_burden = zscore_module(m_expr[m_surv.index], dn_g) - zscore_module(m_expr[m_surv.index], up_g)

            r_srs1, p_srs1 = spearmanr(v_burden.values, v_srs["ms1_immunoparalysis_score"].values)
            _, p_mars_mort = mannwhitneyu(
                m_burden[m_surv["mort_28d"] == 1.0],
                m_burden[m_surv["mort_28d"] == 0.0],
            )
            drug_anchoring_rows.append(
                {
                    "generic_name": row["generic_name"],
                    "atc4_code": row["atc4_code"],
                    "prs_total": row["prs_total"],
                    "vanish_burden_vs_ms1_spearman_r": round(float(r_srs1), 4),
                    "vanish_burden_vs_ms1_p": float(p_srs1),
                    "mars_28d_nonsurvivor_diff_mwu_p": float(p_mars_mort),
                }
            )
        pd.DataFrame(drug_anchoring_rows).to_csv(OUT_DIR / "drug_module_rct_anchoring.csv", index=False)

    report = {
        "vanish_rct_E_MTAB_7581": {
            "n_total_patients": int(len(v_meta)),
            "n_randomized_steroid_subset": int(len(v_rct_steroid)),
            "sc_ms1_axis_vs_SRS1_auroc": round(auc_srs1, 4),
            "sc_ms1_axis_vs_SRS1_mwu_p": float(p_mwu_srs),
            "mort28d_SRS1_hydrocortisone": round(mort_srs1_hydro, 4),
            "mort28d_SRS1_placebo": round(mort_srs1_plac, 4),
            "mort28d_SRS2_hydrocortisone": round(mort_srs2_hydro, 4),
            "mort28d_SRS2_placebo": round(mort_srs2_plac, 4),
            "hydro_x_SRS2_interaction_OR": round(float(np.exp(vanish_glm.params["hydro_x_srs2"])), 3),
            "hydro_x_SRS2_interaction_p": round(float(vanish_glm.pvalues["hydro_x_srs2"]), 4),
        },
        "mars_cohort_GSE65682": {
            "n_total_samples": int(len(m_meta)),
            "n_with_28d_mortality": int(len(m_surv)),
            "n_28d_deaths": int(m_surv["mort_28d"].sum()),
            "sc_ms1_axis_vs_Mars1_auroc": round(auc_mars1, 4) if auc_mars1 is not None else None,
            "host_dysregulation_adj_OR_per_unit": round(mars_or, 3),
            "host_dysregulation_adj_p": float(mars_p),
        },
        "n_drugs_anchored": len(drug_anchoring_rows),
    }

    with open(OUT_DIR / "rct_transcriptomic_anchoring_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n================ VANISH RCT & MARS 转录组锚定结果 ================")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
