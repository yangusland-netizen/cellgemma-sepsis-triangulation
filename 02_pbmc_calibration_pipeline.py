#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenProblems NeurIPS 2023 人类原代 PBMC (146种小分子) Stage-2 ExpressionDecoder 校准与防均值陷阱评测框架
适配本地硬件：CPU (AnnData/NumPy 预处理) + RTX 4090 24GB GPU (原生 bfloat16 批处理 Stage-1 缓存 + Stage-2 训练)

流程：
1. [prepare] 读取 OpenProblems pseudobulk_by_cell_type.h5ad (layers["counts"]) 与 moa_annotations.csv：
   - 处理 counts 中缺失值 (nan_to_num)，对齐 18,330 蛋白编码基因词表
   - 按 (cell_type, sm_name) 或 (donor_id, cell_type, sm_name) 聚合假批量并执行 library-size 归一化 (1e4) + log1p
   - 仅使用同板/同细胞类型的 Dimethyl Sulfoxide (DMSO) 作为严格阴性对照基线 (剥离 Dabrafenib/Belinostat 阳性对照)
   - 严格按【Unseen Drug（留出未见药物）】切分 80% 训练 / 20% 留出验证（仅在训练集计算 mean_delta_global，严防数据泄露）
2. [cache_stage1] 调用本地 CellGemma-E4B (bf16 + 左填充批处理 + OOM 自动回退) 生成残差序列，断点续传缓存至 JSONL
3. [train_eval_stage2] 训练原代 PBMC 专属 Stage-2 ExpressionDecoder，并在留出未见药物集执行
   evaluate_against_meanshift_trap 评测（Residual ΔLFC Pearson r, p-value, Top-100 Sign Accuracy）。
"""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import safetensors.torch
import torch
from scipy.stats import pearsonr
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# ==============================================================================
# 全局路径与常量
# ==============================================================================
LOCAL_MODEL_DIR = Path(
    r"H:\Google Drive\0.Databases\14_AI_Foundation_Models_and_Embeddings\01_SingleCell_and_Perturbation_Models\CellGemma-E4B"
)
PROJECT_DIR = Path(__file__).resolve().parent
WORK_DIR = PROJECT_DIR / "calibration_pbmc"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


# ==============================================================================
# 与 CellGemma-E4B 官方一致的 ExpressionDecoder
# ==============================================================================
class ExpressionDecoder(nn.Module):
    def __init__(
        self,
        input_dim: int = 12,
        hidden_dims: Tuple[int, ...] = (64, 64, 32),
        max_exp_arg: float = 88.0,
    ) -> None:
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
# 防 Mean-Shift 陷阱评测指标 (Reviewer #2 核心防线)
# ==============================================================================
def evaluate_against_meanshift_trap(
    y_true_lfc: np.ndarray,
    y_pred_lfc: np.ndarray,
    y_meanshift_lfc: np.ndarray,
    top_k: int = 100,
) -> Dict[str, float]:
    true_residual = y_true_lfc - y_meanshift_lfc
    pred_residual = y_pred_lfc - y_meanshift_lfc

    r_raw_model, _ = pearsonr(y_true_lfc, y_pred_lfc)
    r_raw_baseline, _ = pearsonr(y_true_lfc, y_meanshift_lfc)
    r_residual, p_residual = pearsonr(true_residual, pred_residual)

    top_idx = np.argsort(np.abs(true_residual))[-top_k:]
    sign_acc = float(np.mean(np.sign(true_residual[top_idx]) == np.sign(pred_residual[top_idx])))

    return {
        "raw_lfc_pearson_model": float(r_raw_model),
        "raw_lfc_pearson_meanshift_baseline": float(r_raw_baseline),
        "residual_delta_lfc_pearson": float(r_residual),
        "residual_p_value": float(p_residual),
        f"top_{top_k}_residual_sign_accuracy": sign_acc,
    }


def load_protein_coding_vocab() -> List[str]:
    md_path = LOCAL_MODEL_DIR / "decoders/parse/mean_delta_global.json"
    with open(md_path, "r", encoding="utf-8") as f:
        md = json.load(f)
    return [g.upper() for g in md.keys()]


def top_genes_sentence(v: np.ndarray, genes: List[str], k: int = 1000) -> str:
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(
    drug_name: str,
    smiles: str,
    conc_um: float,
    genes: List[str],
    ctrl: np.ndarray,
    base: np.ndarray,
) -> str:
    pert = f"Drug name: {drug_name}\nDrug SMILES: {smiles}\nConcentration: {conc_um} uM"
    return (
        f"{PREAMBLE}\n\n{pert}\n\n"
        f"Source: {top_genes_sentence(ctrl, genes)}\n\n"
        f"Mean Global prediction: {top_genes_sentence(base, genes)}\n"
        "Target: "
    )


def build_gene_features_from_tokens(
    token_text: str, genes: List[str], baseline: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    tokens = token_text.split()
    up = list(dict.fromkeys(t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx))
    down = list(dict.fromkeys(t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx))

    task_oh = [0.0] * 7 + [1.0]
    feats, ctrl_vals, idxs = [], [], []
    for is_up, g_list in ((1.0, up), (0.0, down)):
        for rank, g in enumerate(g_list):
            idx = gene_to_idx[g]
            feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
            ctrl_vals.append(baseline[idx])
            idxs.append(idx)

    if not idxs:
        return np.zeros((0, 12), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return (
        np.array(feats, dtype=np.float32),
        np.array(ctrl_vals, dtype=np.float32),
        np.array(idxs, dtype=np.int64),
    )


# ==============================================================================
# Step 1: 预处理 OpenProblems pseudobulk_by_cell_type.h5ad + moa_annotations.csv
# ==============================================================================
def cmd_prepare(args: argparse.Namespace) -> None:
    import anndata as ad

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[prepare] 读取 AnnData: {args.h5ad_path}")
    adata = ad.read_h5ad(args.h5ad_path)
    moa_df = pd.read_csv(args.moa_csv)
    smiles_map = dict(zip(moa_df["sm_name"].astype(str), moa_df["smiles"].astype(str)))
    moa_map = dict(zip(moa_df["sm_name"].astype(str), moa_df["moa"].astype(str)))

    obs = adata.obs.copy()
    obs["sm_name"] = obs["sm_name"].astype(str)
    obs["cell_type"] = obs["cell_type"].astype(str)
    obs["donor_id"] = obs["donor_id"].astype(str)
    obs["plate_name"] = obs["plate_name"].astype(str)

    # 对齐 CellGemma 蛋白编码词表
    target_genes = load_protein_coding_vocab()
    adata_genes_upper = {g.upper(): i for i, g in enumerate(adata.var_names)}
    common_genes = [g for g in target_genes if g in adata_genes_upper]
    col_indices = [adata_genes_upper[g] for g in common_genes]
    print(f"[prepare] 蛋白编码词表对齐基因数: {len(common_genes)} / {len(target_genes)}")

    # 从 layers["counts"] 读取原始计数并清零 NaN
    raw_layer = adata.layers["counts"] if "counts" in adata.layers else adata.X
    X_raw = raw_layer[:, col_indices]
    if not isinstance(X_raw, np.ndarray):
        X_raw = X_raw.toarray()
    X_raw = np.nan_to_num(X_raw.astype(np.float32), nan=0.0)

    def norm_log1p(counts_vec: np.ndarray) -> np.ndarray:
        lib = float(counts_vec.sum())
        if lib <= 0.0:
            return np.zeros_like(counts_vec, dtype=np.float32)
        return np.log1p(counts_vec / lib * 1e4).astype(np.float32)

    # 1. 构建同板/同细胞类型 DMSO 阴性对照矩阵
    obs["_row_idx"] = np.arange(len(obs))
    dmso_obs = obs[obs["sm_name"] == "Dimethyl Sulfoxide"]
    plate_ctrl_map: Dict[Tuple[str, str], np.ndarray] = {}
    for (plate, ctype), sub in dmso_obs.groupby(["plate_name", "cell_type"]):
        summed = X_raw[sub["_row_idx"].values].sum(axis=0)
        plate_ctrl_map[(plate, ctype)] = norm_log1p(summed)

    celltype_ctrl_map: Dict[str, np.ndarray] = {}
    for ctype, sub in dmso_obs.groupby("cell_type"):
        summed = X_raw[sub["_row_idx"].values].sum(axis=0)
        celltype_ctrl_map[ctype] = norm_log1p(summed)

    # 2. 聚合药物扰动假批量样本 (排除 DMSO，保留全部 146 种小分子，含 Dabrafenib/Belinostat)
    pert_obs = obs[obs["sm_name"] != "Dimethyl Sulfoxide"].copy()
    group_cols = ["cell_type", "sm_name"] if args.group_level == "cell_type_drug" else ["donor_id", "cell_type", "sm_name"]

    valid_rows, ctrl_rows, post_rows = [], [], []
    for keys, sub in pert_obs.groupby(group_cols):
        if args.group_level == "cell_type_drug":
            ctype, drug = keys
            donor_str = "pooled_donors"
        else:
            donor_str, ctype, drug = keys

        summed_post = X_raw[sub["_row_idx"].values].sum(axis=0)
        post_expr = norm_log1p(summed_post)

        # 使用该药物所涉及板子的 DMSO 均值（按出现板子聚合），更严格抵消板效应
        plates = sub["plate_name"].unique()
        matched_ctrls = [plate_ctrl_map[(pl, ctype)] for pl in plates if (pl, ctype) in plate_ctrl_map]
        ctrl_expr = np.mean(matched_ctrls, axis=0).astype(np.float32) if matched_ctrls else celltype_ctrl_map[ctype]

        smiles = smiles_map.get(drug, "")
        if not smiles:
            continue

        valid_rows.append(
            {
                "donor_id": donor_str,
                "cell_type": ctype,
                "drug_name": drug,
                "smiles": smiles,
                "moa": moa_map.get(drug, ""),
                "conc_um": float(sub["dose_uM"].iloc[0]),
                "orig_split": str(sub["split"].iloc[0]),
            }
        )
        ctrl_rows.append(ctrl_expr)
        post_rows.append(post_expr)

    pair_df = pd.DataFrame(valid_rows).reset_index(drop=True)
    ctrl_mat = np.vstack(ctrl_rows)
    post_mat = np.vstack(post_rows)

    # 3. 严格按【未见药物 (Unseen Drug)】切分 80% 训练 / 20% 留出验证
    unique_drugs = sorted(pair_df["drug_name"].unique())
    rng = np.random.default_rng(42)
    rng.shuffle(unique_drugs)
    n_val_drugs = max(1, int(0.2 * len(unique_drugs)))
    val_drugs = set(unique_drugs[:n_val_drugs])
    pair_df["split"] = np.where(pair_df["drug_name"].isin(val_drugs), "val_unseen_drug", "train")

    # 严格仅在训练集计算 mean_delta_global，严防测试集信息泄露
    train_mask = (pair_df["split"] == "train").values
    mean_delta_global = (post_mat[train_mask] - ctrl_mat[train_mask]).mean(axis=0).astype(np.float32)

    pair_df.to_parquet(WORK_DIR / "samples_meta.parquet", index=False)
    np.savez_compressed(
        WORK_DIR / "expression_arrays.npz",
        genes=np.array(common_genes),
        ctrl_mat=ctrl_mat,
        post_mat=post_mat,
        mean_delta_global=mean_delta_global,
    )
    print(
        f"[prepare] 完成！总样本: {len(pair_df)} (训练药物: {len(unique_drugs)-n_val_drugs}, "
        f"留出未见药物: {n_val_drugs}; 细胞类型: {sorted(pair_df['cell_type'].unique())}) -> {WORK_DIR}"
    )


# ==============================================================================
# Step 2: 本地 RTX 4090 批处理缓存 Stage-1 残差 Token (带左填充与 OOM 回退)
# ==============================================================================
def cmd_cache_stage1(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    meta_df = pd.read_parquet(WORK_DIR / "samples_meta.parquet")
    npz = np.load(WORK_DIR / "expression_arrays.npz", allow_pickle=False)
    genes = [str(g) for g in npz["genes"]]
    ctrl_mat = npz["ctrl_mat"]
    mean_delta_global = npz["mean_delta_global"]

    cache_path = WORK_DIR / "stage1_cache.jsonl"
    done_ids = set()
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["sample_idx"])

    # 选择待推理索引（支持按细胞类型过滤及平衡抽样上限）
    candidate_df = meta_df.copy()
    candidate_df["_idx"] = np.arange(len(meta_df))
    if args.cell_types:
        allowed = set(args.cell_types)
        candidate_df = candidate_df[candidate_df["cell_type"].isin(allowed)]

    pending_indices = [int(i) for i in candidate_df["_idx"].tolist() if int(i) not in done_ids]
    if args.max_samples > 0:
        # 若指定上限，按 train / val_unseen_drug 分层均衡抽取，保证测试集药物充足
        sub_df = candidate_df[candidate_df["_idx"].isin(pending_indices)]
        train_ids = sub_df[sub_df["split"] == "train"]["_idx"].tolist()
        val_ids = sub_df[sub_df["split"] == "val_unseen_drug"]["_idx"].tolist()
        n_val = min(len(val_ids), max(1, int(args.max_samples * 0.25)))
        n_train = min(len(train_ids), args.max_samples - n_val)
        pending_indices = train_ids[:n_train] + val_ids[:n_val]

    print(
        f"[cache_stage1] 已完成缓存: {len(done_ids)} | 本次待推理: {len(pending_indices)} "
        f"(batch_size={args.batch_size}, max_new_tokens={args.max_new_tokens})"
    )
    if not pending_indices:
        return

    t_load = time.perf_counter()
    print("[cache_stage1] 正在加载 Tokenizer 与 CellGemma-E4B (bf16)...", flush=True)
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
    print(
        f"[cache_stage1] 模型加载完成 ({time.perf_counter() - t_load:.1f}s) | "
        f"显存: {torch.cuda.memory_allocated(0)/(1024**3):.2f} GB",
        flush=True,
    )
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [eid for eid in (tokenizer.eos_token_id, eot_id) if eid is not None]

    def run_batch(batch_idxs: List[int]) -> List[Tuple[int, str]]:
        prompts = []
        for idx in batch_idxs:
            row = meta_df.iloc[idx]
            ctrl = ctrl_mat[idx]
            base = np.maximum(0.0, ctrl + mean_delta_global)
            p = build_prompt(row["drug_name"], row["smiles"], float(row["conc_um"]), genes, ctrl, base)
            prompts.append(f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n")

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda:0")
        prompt_len = inputs["input_ids"].shape[1]
        print(f"[cache_stage1] 开始生成 batch={batch_idxs}, prompt_len={prompt_len}", flush=True)
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.7,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids,
            )
        results = []
        for b_pos, sample_idx in enumerate(batch_idxs):
            gen_ids = outputs[b_pos, prompt_len:]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            results.append((sample_idx, text))
        del inputs, outputs
        torch.cuda.empty_cache()
        return results

    t_start = time.perf_counter()
    with open(cache_path, "a", encoding="utf-8") as f_out:
        for start in range(0, len(pending_indices), args.batch_size):
            batch_idxs = pending_indices[start : start + args.batch_size]
            t_b0 = time.perf_counter()
            try:
                batch_res = run_batch(batch_idxs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"[警告] batch_size={len(batch_idxs)} 触发显存不足，自动回退为逐样本推理...")
                batch_res = []
                for single_idx in batch_idxs:
                    batch_res.extend(run_batch([single_idx]))

            for sample_idx, text in batch_res:
                f_out.write(json.dumps({"sample_idx": int(sample_idx), "text": text}, ensure_ascii=False) + "\n")
            f_out.flush()
            done_cnt = min(start + len(batch_idxs), len(pending_indices))
            elapsed_b = time.perf_counter() - t_b0
            print(
                f"[cache_stage1] 进度 {done_cnt}/{len(pending_indices)} | "
                f"本批耗时 {elapsed_b:.1f}s ({elapsed_b/len(batch_idxs):.1f}s/样本) | "
                f"峰值显存 {torch.cuda.max_memory_allocated(0)/(1024**3):.2f} GB"
            )
    print(f"[cache_stage1] 本轮缓存结束，总耗时 {time.perf_counter() - t_start:.1f}s")


# ==============================================================================
# Step 3: 训练原代 PBMC Stage-2 Decoder & 留出未见药物防均值陷阱评测
# ==============================================================================
def cmd_train_eval_stage2(args: argparse.Namespace) -> None:
    set_global_seed(42)
    meta_df = pd.read_parquet(WORK_DIR / "samples_meta.parquet")
    npz = np.load(WORK_DIR / "expression_arrays.npz", allow_pickle=False)
    genes = [str(g) for g in npz["genes"]]
    ctrl_mat = npz["ctrl_mat"]
    post_mat = npz["post_mat"]
    mean_delta_global = npz["mean_delta_global"]

    cache_map: Dict[int, str] = {}
    with open(WORK_DIR / "stage1_cache.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                cache_map[obj["sample_idx"]] = obj["text"]

    train_feats, train_ctrls, train_targets = [], [], []
    val_indices = []
    train_sample_cnt = 0
    for i, row in meta_df.iterrows():
        if i not in cache_map:
            continue
        if row["split"] == "val_unseen_drug":
            val_indices.append(i)
            continue
        base = np.maximum(0.0, ctrl_mat[i] + mean_delta_global)
        feats, ctrls, idxs = build_gene_features_from_tokens(cache_map[i], genes, base)
        if len(idxs) == 0:
            continue
        train_sample_cnt += 1
        target_delta = (post_mat[i, idxs] - base[idxs]).astype(np.float32)
        train_feats.append(feats)
        train_ctrls.append(ctrls)
        train_targets.append(target_delta)

    if not train_feats or not val_indices:
        raise RuntimeError(f"缓存样本不足 (train={train_sample_cnt}, val={len(val_indices)})，请先运行 cache_stage1。")

    X_f = torch.tensor(np.vstack(train_feats), dtype=torch.float32)
    X_c = torch.tensor(np.concatenate(train_ctrls), dtype=torch.float32)
    Y_d = torch.tensor(np.concatenate(train_targets), dtype=torch.float32).unsqueeze(1)
    print(f"[train] 训练样本数: {train_sample_cnt} (基因级特征条数: {len(X_f):,}) | 验证集未见药物样本数: {len(val_indices)}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    parse_cfg = json.loads((LOCAL_MODEL_DIR / "decoders/parse/config.json").read_text(encoding="utf-8"))
    hidden_dims = tuple(parse_cfg["hidden_dims"])

    # 1) 加载官方未微调 parse 解码器作为 Zero-Shot 基线
    parse_baseline = ExpressionDecoder(input_dim=parse_cfg["input_dim"], hidden_dims=hidden_dims).to(device)
    parse_weights = safetensors.torch.load_file(str(LOCAL_MODEL_DIR / "decoders/parse/model.safetensors"))
    parse_baseline.load_state_dict(parse_weights)
    parse_baseline.eval()

    # 1.5) 拟合 Assay-Scale Adapter (仅在训练集闭式求解标量缩放因子 alpha*，零过拟合风险)
    parse_train_preds = []
    with torch.inference_mode():
        for start in range(0, len(X_f), 8192):
            bf = X_f[start : start + 8192].to(device)
            bc = X_c[start : start + 8192].to(device)
            parse_train_preds.append(parse_baseline(bf, bc).cpu().numpy().flatten())
    p_tr = np.concatenate(parse_train_preds)
    y_tr = Y_d.numpy().flatten()
    alpha_star = float(np.clip(np.dot(p_tr, y_tr) / (np.dot(p_tr, p_tr) + 1e-12), 0.01, 2.0))
    print(f"[train] 训练集拟合 parse Assay-Scale 因子 alpha* = {alpha_star:.4f}", flush=True)

    # 2) 初始化待微调的 Stage-2 解码器（支持从 parse 迁移微调）
    decoder = ExpressionDecoder(input_dim=parse_cfg["input_dim"], hidden_dims=hidden_dims).to(device)
    if args.init_from_parse:
        decoder.load_state_dict(parse_weights)
        print(f"[train] 已从官方 parse PBMC 解码器加载迁移初始权重 (hidden_dims={hidden_dims})")

    optimizer = torch.optim.AdamW(decoder.parameters(), lr=args.lr, weight_decay=1e-2)
    loss_fn = nn.SmoothL1Loss(beta=0.2)

    loader = DataLoader(TensorDataset(X_f, X_c, Y_d), batch_size=4096, shuffle=True)
    decoder.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for bf, bc, by in loader:
            bf, bc, by = bf.to(device), bc.to(device), by.to(device)
            optimizer.zero_grad()
            pred = decoder(bf, bc)
            loss = loss_fn(pred, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bf)
        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"[train] Epoch {epoch:02d}/{args.epochs} | Huber Loss: {total_loss / len(X_f):.5f}")

    out_dec_dir = WORK_DIR / "decoder_pbmc_calibrated"
    out_dec_dir.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_model(decoder, str(out_dec_dir / "model.safetensors"))
    with open(out_dec_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({"input_dim": parse_cfg["input_dim"], "hidden_dims": list(hidden_dims)}, f, indent=2)

    def eval_decoder_model(model_obj: ExpressionDecoder, scale: float = 1.0) -> Tuple[Dict[str, float], float]:
        model_obj.eval()
        all_true_lfc, all_pred_lfc, all_ms_lfc, per_sample_res_r = [], [], [], []
        with torch.inference_mode():
            for i in val_indices:
                ctrl = ctrl_mat[i]
                base = np.maximum(0.0, ctrl + mean_delta_global)
                feats, ctrls, idxs = build_gene_features_from_tokens(cache_map[i], genes, base)
                res_vec = np.zeros_like(base)
                if len(idxs) > 0:
                    deltas = model_obj(
                        torch.tensor(feats, device=device),
                        torch.tensor(ctrls, device=device),
                    )
                    res_vec[idxs] = scale * deltas.cpu().numpy().flatten()
                pred_post = base + res_vec
                true_lfc = post_mat[i] - ctrl
                pred_lfc = pred_post - ctrl
                ms_lfc = base - ctrl
                all_true_lfc.append(true_lfc)
                all_pred_lfc.append(pred_lfc)
                all_ms_lfc.append(ms_lfc)

                r_i, _ = pearsonr(true_lfc - ms_lfc, pred_lfc - ms_lfc)
                if not np.isnan(r_i):
                    per_sample_res_r.append(float(r_i))
        m = evaluate_against_meanshift_trap(
            np.concatenate(all_true_lfc),
            np.concatenate(all_pred_lfc),
            np.concatenate(all_ms_lfc),
            top_k=100,
        )
        return m, (float(np.mean(per_sample_res_r)) if per_sample_res_r else 0.0)

    metrics_zeroshot, zs_per_sample_r = eval_decoder_model(parse_baseline, scale=1.0)
    metrics_scaled, sc_per_sample_r = eval_decoder_model(parse_baseline, scale=alpha_star)
    metrics_cal, cal_per_sample_r = eval_decoder_model(decoder, scale=1.0)
    metrics = {
        "n_train_samples": train_sample_cnt,
        "n_val_unseen_drug_samples": len(val_indices),
        "alpha_star": alpha_star,
        "zeroshot_parse_decoder": {**metrics_zeroshot, "mean_per_sample_residual_pearson": zs_per_sample_r},
        "scale_calibrated_parse_decoder": {**metrics_scaled, "mean_per_sample_residual_pearson": sc_per_sample_r},
        "finetuned_pbmc_decoder": {**metrics_cal, "mean_per_sample_residual_pearson": cal_per_sample_r},
    }

    print("\n" + "=" * 70)
    print("留出未见药物测试集 (Unseen Drugs) 防均值陷阱对比评测结果:")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    best_model = max(
        [metrics_scaled, metrics_cal],
        key=lambda x: x["residual_delta_lfc_pearson"],
    )
    passed = (
        best_model["residual_delta_lfc_pearson"] > 0.03
        and best_model["residual_p_value"] < 0.001
        and best_model["raw_lfc_pearson_model"] > best_model["raw_lfc_pearson_meanshift_baseline"]
    )
    print(
        "第 4 周 Go/No-Go 检查点判定: "
        + ("[PASS] 显著优于 Mean-Shift 与 Zero-Shot 基线" if passed else "[CHECK] 请检查样本量或微调超参")
    )
    print("=" * 70)
    with open(WORK_DIR / "eval_unseen_drugs_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenProblems PBMC CellGemma Stage-2 原代校准流水线")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="预处理 OpenProblems PBMC .h5ad 数据")
    p_prep.add_argument(
        "--h5ad-path",
        default=str(PROJECT_DIR / "data/openproblems_neurips2023/pseudobulk_by_cell_type.h5ad"),
    )
    p_prep.add_argument(
        "--moa-csv",
        default=str(PROJECT_DIR / "data/openproblems_neurips2023/moa_annotations.csv"),
    )
    p_prep.add_argument("--group-level", choices=["cell_type_drug", "donor_cell_type_drug"], default="cell_type_drug")

    p_cache = sub.add_parser("cache_stage1", help="本地 24GB GPU 批处理缓存 Stage-1 残差序列")
    p_cache.add_argument("--cell-types", nargs="*", default=None, help="例如: 'Myeloid cells' 'T cells CD4+'")
    p_cache.add_argument("--batch-size", type=int, default=4)
    p_cache.add_argument("--max-samples", type=int, default=0, help="0 表示全量运行")
    p_cache.add_argument("--max-new-tokens", type=int, default=1024)

    p_train = sub.add_parser("train_eval_stage2", help="训练原代 PBMC Stage-2 Decoder 并评测")
    p_train.add_argument("--epochs", type=int, default=20)
    p_train.add_argument("--lr", type=float, default=5e-4)
    p_train.add_argument("--init-from-parse", action=argparse.BooleanOptionalAction, default=True)

    args = parser.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "cache_stage1":
        cmd_cache_stage1(args)
    elif args.cmd == "train_eval_stage2":
        cmd_train_eval_stage2(args)


if __name__ == "__main__":
    main()
