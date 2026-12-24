#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真实人类脓毒症单细胞 (GSE167363) MS1 免疫麻痹单核态 + T/NK 淋巴细胞 CellGemma-E4B 虚拟药物高通量筛选
- 数据源：公开人类脓毒症与健康对照 PBMC 10x scRNA-seq (GEO: GSE167363_RAW.tar)
- 药物库：configs/icu_atc_drug_dictionary.json (58 种急诊/ICU 常用小分子 × 临床等效血药峰浓度 Cmax)
- 模型底座：本地 CellGemma-E4B (bfloat16, RTX 4090) + OpenProblems 原代校准 parse Stage-2 ExpressionDecoder
- 产出：
  1) outputs/sepsis_virtual_screen/sepsis_drug_prs_scores.csv (58种药物的 MS1 逆转分、MHC-II 恢复分、T/NK 毒性惩罚与综合 PRS)
  2) outputs/sepsis_virtual_screen/within_atc_divergent_pairs.csv (同 ATC-4 类别正反分化药物对 ΔPRS 与阴性对照药物对)
"""

import gzip
import json
import shutil
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import safetensors.torch
import scipy.io
import scipy.sparse as sp
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==============================================================================
# 全局路径与参数
# ==============================================================================
LOCAL_MODEL_DIR = Path(
    r"H:\Google Drive\0.Databases\14_AI_Foundation_Models_and_Embeddings\01_SingleCell_and_Perturbation_Models\CellGemma-E4B"
)
PROJECT_DIR = Path(__file__).resolve().parent
TAR_PATH = PROJECT_DIR / "data/sepsis_omics/GSE167363_RAW.tar"
DICT_PATH = PROJECT_DIR / "configs/icu_atc_drug_dictionary.json"
CAL_METRICS_PATH = PROJECT_DIR / "calibration_pbmc/eval_unseen_drugs_metrics.json"
OUT_DIR = PROJECT_DIR / "outputs/sepsis_virtual_screen"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# Reyes et al. Nature Medicine 2020 经典 MS1 免疫麻痹高表达基因与下调抗原呈递基因
MS1_UP_MARKERS = [
    "S100A8", "S100A9", "S100A12", "RETN", "IL1R2", "ALOX5AP",
    "CLU", "CD163", "VCAN", "PLAC8", "MCEMP1", "THBS1", "SOCS3", "ARG1", "MMP8",
]
MHC2_AG_MARKERS = ["HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1", "CD74", "CIITA"]
TNK_PROTECTIVE_MARKERS = [
    "PRF1", "GZMB", "GZMA", "GNLY", "NKG7", "IFNG", "IL7R",
    "CD3D", "CD3E", "CD247", "ZAP70", "LCK", "TBX21", "EOMES", "BCL2",
]


class ExpressionDecoder(nn.Module):
    def __init__(self, input_dim: int = 12, hidden_dims: Tuple[int, ...] = (32, 32, 32), max_exp_arg: float = 88.0) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: List[nn.Module] = [self.bn0]
        d = input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


# ==============================================================================
# 1. 从 GSE167363 提取人类原代脓毒症 MS1 单核态、健康单核基线与脓毒症 T/NK 基线
# ==============================================================================
def build_sepsis_profiles(vocab_genes: List[str]) -> Dict[str, np.ndarray]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prof_npz = OUT_DIR / "gse167363_sepsis_profiles.npz"
    if prof_npz.exists():
        npz = np.load(prof_npz, allow_pickle=False)
        return {k: npz[k] for k in npz.files}

    print("[GSE167363] 解压 10x 单细胞矩阵并鉴定原代 MS1 单核细胞与 T/NK 亚群...", flush=True)
    tmp_dir = Path(tempfile.gettempdir()) / "gse167363_extract_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(TAR_PATH, "r") as tf:
        tf.extractall(tmp_dir)

    # 聚焦基线 T0 脓毒症样本与健康对照 (HC1, HC2, P25_T0, P50_T0, NSES_T0, S2_T0, S3_T0)
    mtx_files = sorted(tmp_dir.glob("*_matrix.mtx.gz"))
    vocab_idx = {g: i for i, g in enumerate(vocab_genes)}
    G = len(vocab_genes)

    hc_mono_counts = np.zeros(G, dtype=np.float64)
    sepsis_ms1_counts = np.zeros(G, dtype=np.float64)
    sepsis_tnk_counts = np.zeros(G, dtype=np.float64)
    n_hc_mono, n_sep_ms1, n_sep_tnk = 0, 0, 0

    for mtx_p in mtx_files:
        prefix = mtx_p.name.replace("_matrix.mtx.gz", "")
        is_hc = "_HC" in prefix
        is_t0_sepsis = ("_T0" in prefix) and (not is_hc)
        if not (is_hc or is_t0_sepsis):
            continue

        feat_p = tmp_dir / f"{prefix}_features.tsv.gz"
        with gzip.open(feat_p, "rt", encoding="utf-8") as f:
            raw_feats = [line.strip().split("\t") for line in f if line.strip()]
        symbols = [r[1].upper() if len(r) > 1 else r[0].upper() for r in raw_feats]

        with gzip.open(mtx_p, "rb") as f:
            mat = scipy.io.mmread(f).tocsc()  # genes x cells

        # 质控：每细胞至少 250 个基因，且线粒体比例 < 20%
        n_genes_cell = np.diff(mat.indptr)
        cell_totals = np.asarray(mat.sum(axis=0)).ravel()
        mt_rows = [idx for idx, s in enumerate(symbols) if s.startswith("MT-")]
        mt_sum = np.asarray(mat[mt_rows, :].sum(axis=0)).ravel() if mt_rows else np.zeros_like(cell_totals)
        keep_cells = (n_genes_cell >= 250) & (cell_totals >= 500) & (mt_sum / np.maximum(cell_totals, 1.0) < 0.20)
        mat = mat[:, keep_cells]
        cell_totals = cell_totals[keep_cells]
        if mat.shape[1] == 0:
            continue

        sym_to_row: Dict[str, int] = {}
        for r_idx, s in enumerate(symbols):
            if s not in sym_to_row:
                sym_to_row[s] = r_idx

        def score_gene_set(gset: List[str]) -> np.ndarray:
            rows = [sym_to_row[g] for g in gset if g in sym_to_row]
            if not rows:
                return np.zeros(mat.shape[1], dtype=np.float32)
            sub = mat[rows, :].toarray().astype(np.float32)
            norm_sub = np.log1p(sub / cell_totals[None, :] * 1e4)
            return norm_sub.mean(axis=0)

        mono_score = score_gene_set(["LYZ", "CD14", "FCN1", "CST3", "CTSS"])
        tnk_score = score_gene_set(["CD3D", "CD3E", "NKG7", "GNLY", "IL7R", "CCL5"])
        ms1_up = score_gene_set(MS1_UP_MARKERS)
        mhc2_sc = score_gene_set(MHC2_AG_MARKERS)
        ms1_index = ms1_up - 0.8 * mhc2_sc

        is_mono = (mono_score > 1.2) & (mono_score > tnk_score + 0.5)
        is_tnk = (tnk_score > 1.0) & (tnk_score > mono_score + 0.3)

        # 构建对齐到 vocab_genes (18,330) 的行映射
        src_rows, dst_rows = [], []
        for g_sym, v_i in vocab_idx.items():
            if g_sym in sym_to_row:
                src_rows.append(sym_to_row[g_sym])
                dst_rows.append(v_i)

        if is_hc:
            sel = np.where(is_mono)[0]
            if len(sel) > 0:
                summed = np.asarray(mat[:, sel][src_rows, :].sum(axis=1)).ravel()
                hc_mono_counts[dst_rows] += summed
                n_hc_mono += len(sel)
        elif is_t0_sepsis:
            mono_cells = np.where(is_mono)[0]
            if len(mono_cells) >= 10:
                # 取脓毒症单核细胞中 MS1 指数上半区 (免疫麻痹 MS1 态)
                thresh = np.median(ms1_index[mono_cells])
                ms1_cells = mono_cells[ms1_index[mono_cells] >= thresh]
                summed_m = np.asarray(mat[:, ms1_cells][src_rows, :].sum(axis=1)).ravel()
                sepsis_ms1_counts[dst_rows] += summed_m
                n_sep_ms1 += len(ms1_cells)

            tnk_cells = np.where(is_tnk)[0]
            if len(tnk_cells) >= 10:
                summed_t = np.asarray(mat[:, tnk_cells][src_rows, :].sum(axis=1)).ravel()
                sepsis_tnk_counts[dst_rows] += summed_t
                n_sep_tnk += len(tnk_cells)

        print(f"  已解析 {prefix}: 有效细胞 {mat.shape[1]}", flush=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(
        f"[GSE167363] 细胞聚合完成: 健康单核={n_hc_mono:,} | 脓毒症 MS1 单核={n_sep_ms1:,} | 脓毒症 T/NK={n_sep_tnk:,}",
        flush=True,
    )

    def to_log1p_cp10k(cnt: np.ndarray) -> np.ndarray:
        tot = float(cnt.sum())
        return np.log1p(cnt / max(tot, 1.0) * 1e4).astype(np.float32)

    x_hc_mono = to_log1p_cp10k(hc_mono_counts)
    x_sep_ms1 = to_log1p_cp10k(sepsis_ms1_counts)
    x_sep_tnk = to_log1p_cp10k(sepsis_tnk_counts)
    r_ms1 = (x_sep_ms1 - x_hc_mono).astype(np.float32)

    np.savez_compressed(
        prof_npz,
        x_hc_mono=x_hc_mono,
        x_sep_ms1=x_sep_ms1,
        x_sep_tnk=x_sep_tnk,
        r_ms1=r_ms1,
        counts_meta=np.array([n_hc_mono, n_sep_ms1, n_sep_tnk], dtype=np.int64),
    )
    return {
        "x_hc_mono": x_hc_mono,
        "x_sep_ms1": x_sep_ms1,
        "x_sep_tnk": x_sep_tnk,
        "r_ms1": r_ms1,
    }


def top_genes_sentence(v: np.ndarray, genes: List[str], k: int = 1000) -> str:
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(drug_name: str, smiles: str, conc_um: float, genes: List[str], ctrl: np.ndarray, base: np.ndarray) -> str:
    pert = f"Drug name: {drug_name}\nDrug SMILES: {smiles}\nConcentration: {conc_um} uM"
    return (
        f"{PREAMBLE}\n\n{pert}\n\n"
        f"Source: {top_genes_sentence(ctrl, genes)}\n\n"
        f"Mean Global prediction: {top_genes_sentence(base, genes)}\n"
        "Target: "
    )


def reconstruct_residual(
    token_text: str,
    genes: List[str],
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
    alpha_scale: float,
    device: torch.device,
) -> Tuple[np.ndarray, int, int]:
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    tokens = token_text.split()
    up = list(dict.fromkeys(t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx))
    down = list(dict.fromkeys(t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx))
    res_vec = np.zeros_like(baseline, dtype=np.float32)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrls, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrls.append(baseline[idx])
                idxs.append(idx)
        with torch.inference_mode():
            deltas = decoder(
                torch.tensor(feats, dtype=torch.float32, device=device),
                torch.tensor(ctrls, dtype=torch.float32, device=device),
            )
        res_vec[idxs] = alpha_scale * deltas.cpu().numpy().flatten()
    return res_vec, len(up), len(down)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(DICT_PATH, "r", encoding="utf-8") as f:
        drugs = json.load(f)["drugs"]

    with open(LOCAL_MODEL_DIR / "decoders/parse/mean_delta_global.json", "r", encoding="utf-8") as f:
        parse_md_dict = json.load(f)
    vocab_genes = [g.upper() for g in parse_md_dict.keys()]
    gene_to_idx = {g: i for i, g in enumerate(vocab_genes)}
    mean_delta_parse = np.array([float(parse_md_dict[g]) for g in parse_md_dict.keys()], dtype=np.float32)

    alpha_scale = 0.01224
    if CAL_METRICS_PATH.exists():
        cal_m = json.loads(CAL_METRICS_PATH.read_text(encoding="utf-8"))
        alpha_scale = float(cal_m.get("alpha_star", alpha_scale))
    mean_delta_scaled = mean_delta_parse * alpha_scale

    profs = build_sepsis_profiles(vocab_genes)
    x_ms1 = profs["x_sep_ms1"]
    x_tnk = profs["x_sep_tnk"]
    r_ms1 = profs["r_ms1"]

    # 打印校验真实脓毒症 MS1 病理残差方向 (S100A8/A9/RETN/IL1R2 vs HLA-DRA/CD74)
    top_up_idx = np.argsort(r_ms1)[::-1][:12]
    top_dn_idx = np.argsort(r_ms1)[:12]
    print(f"[病理残差校验] Sepsis MS1 Top 上调: {[vocab_genes[i] for i in top_up_idx]}", flush=True)
    print(f"[病理残差校验] Sepsis MS1 Top 下调: {[vocab_genes[i] for i in top_dn_idx]}", flush=True)

    # 2. 构建待推理任务 (58 药 × 2 细胞态 = 116 条，支持断点续传)
    cache_jsonl = OUT_DIR / "sepsis_screen_stage1_cache.jsonl"
    cached: Dict[str, str] = {}
    if cache_jsonl.exists():
        with open(cache_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    cached[obj["key"]] = obj["text"]

    tasks = []
    for d in drugs:
        for ctype, ctrl_vec in (("MS1_Monocyte", x_ms1), ("Sepsis_TNK", x_tnk)):
            key = f"{d['generic_name']}__{ctype}"
            if key not in cached:
                base_vec = np.maximum(0.0, ctrl_vec + mean_delta_scaled)
                p = build_prompt(
                    d["generic_name"], d["smiles"], float(d["clinical_cmax_um"]), vocab_genes, ctrl_vec, base_vec
                )
                tasks.append((key, f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n"))

    print(f"[Stage-1 筛选] 已缓存: {len(cached)} | 待推理: {len(tasks)}", flush=True)
    if tasks:
        t_load = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(str(LOCAL_MODEL_DIR), local_files_only=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            str(LOCAL_MODEL_DIR),
            dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="sdpa",
            local_files_only=True,
        ).eval()
        print(f"[Stage-1 筛选] CellGemma-E4B 加载完成 ({time.perf_counter()-t_load:.1f}s)", flush=True)
        eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
        eos_ids = [eid for eid in (tokenizer.eos_token_id, eot_id) if eid is not None]

        batch_size = 4
        with open(cache_jsonl, "a", encoding="utf-8") as f_out:
            for start in range(0, len(tasks), batch_size):
                batch = tasks[start : start + batch_size]
                b_keys = [x[0] for x in batch]
                b_prompts = [x[1] for x in batch]
                tb0 = time.perf_counter()
                inputs = tokenizer(b_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
                plen = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=1024,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=eos_ids,
                    )
                for idx_b, k_str in enumerate(b_keys):
                    txt = tokenizer.decode(outputs[idx_b, plen:], skip_special_tokens=True).strip()
                    cached[k_str] = txt
                    f_out.write(json.dumps({"key": k_str, "text": txt}, ensure_ascii=False) + "\n")
                f_out.flush()
                del inputs, outputs
                torch.cuda.empty_cache()
                print(
                    f"[Stage-1 筛选] 进度 {min(start+batch_size, len(tasks))}/{len(tasks)} | "
                    f"耗时 {time.perf_counter()-tb0:.1f}s",
                    flush=True,
                )
        del model
        torch.cuda.empty_cache()

    # 3. 使用原代校准 Stage-2 解码器计算病理逆转指数 PRS(d, c)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    p_cfg = json.loads((LOCAL_MODEL_DIR / "decoders/parse/config.json").read_text(encoding="utf-8"))
    decoder = ExpressionDecoder(p_cfg["input_dim"], tuple(p_cfg["hidden_dims"])).to(device)
    decoder.load_state_dict(safetensors.torch.load_file(str(LOCAL_MODEL_DIR / "decoders/parse/model.safetensors")))
    decoder.eval()

    ms1_up_idxs = [gene_to_idx[g] for g in MS1_UP_MARKERS if g in gene_to_idx]
    mhc2_idxs = [gene_to_idx[g] for g in MHC2_AG_MARKERS if g in gene_to_idx]
    tnk_prot_idxs = [gene_to_idx[g] for g in TNK_PROTECTIVE_MARKERS if g in gene_to_idx]
    r_norm = float(np.linalg.norm(r_ms1)) + 1e-12

    rows = []
    for d in drugs:
        gname = d["generic_name"]
        base_mono = np.maximum(0.0, x_ms1 + mean_delta_scaled)
        base_tnk = np.maximum(0.0, x_tnk + mean_delta_scaled)

        res_mono, n_up_m, n_dn_m = reconstruct_residual(
            cached[f"{gname}__MS1_Monocyte"], vocab_genes, base_mono, decoder, alpha_scale, device
        )
        res_tnk, n_up_t, n_dn_t = reconstruct_residual(
            cached[f"{gname}__Sepsis_TNK"], vocab_genes, base_tnk, decoder, alpha_scale, device
        )

        # 全转录组残差逆转余弦 (-cos(delta_mono, r_MS1))
        d_norm = float(np.linalg.norm(res_mono))
        cos_rev = float(-np.dot(res_mono, r_ms1) / (d_norm * r_norm)) if d_norm > 1e-9 else 0.0

        # 核心 MS1 髓系麻痹模块抑制 + MHC-II 抗原呈递恢复 (标准化 Z 分量)
        ms1_suppression = float(-np.mean(res_mono[ms1_up_idxs]) / (alpha_scale + 1e-8))
        mhc2_restoration = float(np.mean(res_mono[mhc2_idxs]) / (alpha_scale + 1e-8))

        # T/NK 保护性细胞毒基因抑制惩罚
        tnk_penalty = float(np.sum(np.maximum(0.0, -res_tnk[tnk_prot_idxs])) / (alpha_scale + 1e-8))

        # Plan A 综合 PRS
        prs_total = cos_rev + 0.25 * (ms1_suppression + mhc2_restoration) - 0.15 * tnk_penalty

        # 记录代表性逆转基因以供 VANISH/MARS 队列锚定
        toks_m = cached[f"{gname}__MS1_Monocyte"].split()
        top_up_pred = [t[1:] for t in toks_m if t.startswith("+")][:15]
        top_dn_pred = [t[1:] for t in toks_m if t.startswith("-")][:15]

        rows.append(
            {
                "generic_name": gname,
                "atc4_code": d["atc4_code"],
                "atc4_name": d["atc4_name"],
                "clinical_cmax_um": d["clinical_cmax_um"],
                "prs_total": round(prs_total, 5),
                "prs_full_cosine_reversal": round(cos_rev, 5),
                "ms1_alarmin_suppression": round(ms1_suppression, 5),
                "mhc2_antigen_restoration": round(mhc2_restoration, 5),
                "tnk_toxicity_penalty": round(tnk_penalty, 5),
                "n_mono_up_tokens": n_up_m,
                "n_mono_down_tokens": n_dn_m,
                "top_up_genes_mono": ";".join(top_up_pred),
                "top_down_genes_mono": ";".join(top_dn_pred),
            }
        )

    scores_df = pd.DataFrame(rows).sort_values("prs_total", ascending=False).reset_index(drop=True)
    scores_df.to_csv(OUT_DIR / "sepsis_drug_prs_scores.csv", index=False)

    # 4. 计算所有同 ATC-4 类别药物对的 ΔPRS (筛选强分化阳性候选对与 ΔPRS≈0 阴性对照对)
    pair_rows = []
    for (atc4, atc_name), sub in scores_df.groupby(["atc4_code", "atc4_name"]):
        sub_s = sub.sort_values("prs_total", ascending=False).reset_index(drop=True)
        for i in range(len(sub_s)):
            for j in range(i + 1, len(sub_s)):
                ra, rb = sub_s.iloc[i], sub_s.iloc[j]
                d_prs = float(ra["prs_total"] - rb["prs_total"])
                pair_rows.append(
                    {
                        "atc4_code": atc4,
                        "atc4_name": atc_name,
                        "beneficial_candidate_dA": ra["generic_name"],
                        "comparator_candidate_dB": rb["generic_name"],
                        "prs_dA": ra["prs_total"],
                        "prs_dB": rb["prs_total"],
                        "delta_prs": round(d_prs, 5),
                        "cos_rev_dA": ra["prs_full_cosine_reversal"],
                        "cos_rev_dB": rb["prs_full_cosine_reversal"],
                    }
                )
    pairs_df = pd.DataFrame(pair_rows).sort_values("delta_prs", ascending=False).reset_index(drop=True)
    pairs_df.to_csv(OUT_DIR / "within_atc_divergent_pairs.csv", index=False)

    print("\n================ Sepsis MS1 虚拟药物筛选 Top 15 同类分化对 ================")
    print(pairs_df.head(15).to_string(index=False))
    print("\n================ 候选阴性对照对 (|ΔPRS| 最小) ================")
    print(pairs_df.tail(8).to_string(index=False))


if __name__ == "__main__":
    main()
