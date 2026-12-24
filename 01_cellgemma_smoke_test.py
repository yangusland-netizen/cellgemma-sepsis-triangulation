#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CellGemma-E4B 本地 24GB GPU (RTX 4090) 全精度 (bfloat16) 冒烟测试脚本
- 直接从本地归档路径加载 (local_files_only=True)，不触发任何网络下载
- 严格遵循官方 README.md 中的 PREAMBLE、Prompt 格式与 ExpressionDecoder 架构
- 验证：
  1) CUDA 与 transformers 对 Gemma4ForCausalLM 的支持情况
  2) tahoe（小分子药物：Panobinostat 与脓毒症常用糖皮质激素 Hydrocortisone）推理
  3) k562（基因敲低：MYC 知识图谱句）推理
  4) parse（人类原代 PBMC 细胞因子 Decoder）权重与基因词表加载校验
  5) 峰值显存占用与单细胞推理耗时统计
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import safetensors.torch
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==============================================================================
# 0. 本地路径与全局可复现配置
# ==============================================================================
LOCAL_MODEL_DIR = Path(
    r"H:\Google Drive\0.Databases\14_AI_Foundation_Models_and_Embeddings\01_SingleCell_and_Perturbation_Models\CellGemma-E4B"
)
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

# 严格逐字匹配官方 CellGemma-E4B/README.md 的 PREAMBLE，禁止修改标点或措辞
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def set_global_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 1. 官方 ExpressionDecoder 架构 (精确对齐 README.md)
# ==============================================================================
class ExpressionDecoder(nn.Module):
    """MLP decoder that predicts the expression change relative to baseline."""

    def __init__(self, input_dim: int, hidden_dims: List[int], max_exp_arg: float = 88.0) -> None:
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


def load_local_json(rel_path: str) -> dict:
    path = LOCAL_MODEL_DIR / rel_path
    if not path.exists():
        raise FileNotFoundError(f"本地文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_local_decoder(name: str) -> Tuple[ExpressionDecoder, Dict[str, float]]:
    cfg = load_local_json(f"decoders/{name}/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights_path = LOCAL_MODEL_DIR / f"decoders/{name}/model.safetensors"
    decoder.load_state_dict(safetensors.torch.load_file(str(weights_path)))
    mean_deltas = load_local_json(f"decoders/{name}/mean_delta_global.json")
    return decoder.eval(), mean_deltas


def load_control_cell(
    controls_all: dict, dataset: str, cell_idx: int, mean_deltas: Dict[str, float]
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    controls = controls_all[dataset]
    genes = [g.upper() for g in controls["genes"]]
    cell = controls["cells"][cell_idx]
    ctrl_expr = np.array(cell["expression"], dtype=np.float32)
    mean_deltas_upper = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([mean_deltas_upper[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline


def top_genes(v: np.ndarray, genes: List[str], k: int = 1000) -> str:
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation_text: str, genes: List[str], ctrl_expr: np.ndarray, baseline: np.ndarray) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )


def parse_genes(text: str, gene_to_idx: Dict[str, int]) -> Tuple[List[str], List[str]]:
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down


def reconstruct(
    text: str,
    genes: List[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, gene_to_idx)
    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(baseline[idx])
                idxs.append(idx)
        with torch.inference_mode():
            deltas = decoder(
                torch.tensor(feats, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr, len(up), len(down)


def generate_residuals(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    temperature: float = 0.7,
    max_new_tokens: int = 2048,
) -> Tuple[str, float]:
    t0 = time.perf_counter()
    inputs = tokenizer(
        f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
        return_tensors="pt",
        add_special_tokens=False,
    ).to("cuda:0")
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [eid for eid in (tokenizer.eos_token_id, eot_id) if eid is not None]

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_ids,
        )
    text = tokenizer.decode(outputs[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    elapsed = time.perf_counter() - t0
    del inputs, outputs
    torch.cuda.empty_cache()
    return text, elapsed


def main() -> None:
    set_global_seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("CellGemma-E4B 本地 24GB GPU 全精度 (bfloat16) 冒烟测试")
    print("=" * 70)

    if not LOCAL_MODEL_DIR.exists():
        raise FileNotFoundError(f"未找到本地模型目录: {LOCAL_MODEL_DIR}")
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA GPU，无法运行本地 CellGemma-E4B bf16 推理。")

    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[硬件] GPU: {gpu_name} | 总显存: {total_vram_gb:.2f} GB")
    if total_vram_gb < 22.0:
        raise MemoryError(f"显存不足 22 GB ({total_vram_gb:.2f} GB)，无法安全运行 bf16 全精度推理。")

    # 1. 加载 Tokenizer 与主模型 (纯本地, native bfloat16, SDPA 省显存注意力)
    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(LOCAL_MODEL_DIR), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(LOCAL_MODEL_DIR),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        max_memory={0: "22GiB"},
        local_files_only=True,
    ).eval()
    load_sec = time.perf_counter() - t_load0
    alloc_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
    print(f"[模型] 加载完成 ({load_sec:.1f}s) | 模型静态显存占用: {alloc_gb:.2f} GB")

    # 2. 校验本地控制样本、知识图谱与 parse 原代 PBMC decoder
    controls_all = load_local_json("controls_sample.json")
    kg = load_local_json("kg_sentences.json")
    parse_decoder, parse_md = load_local_decoder("parse")
    print(
        f"[资产] controls_sample 含数据集: {list(controls_all.keys())} | "
        f"kg_sentences 基因数: {len(kg)} | parse PBMC decoder 基因数: {len(parse_md)}"
    )
    del parse_decoder

    # 3. 冒烟测试 A: Tahoe 小分子药物 (Panobinostat 官方校验 + Hydrocortisone 脓毒症示例)
    tahoe_decoder, tahoe_md = load_local_decoder("tahoe")
    genes_t, ctrl_t, base_t = load_control_cell(controls_all, "tahoe", 0, tahoe_md)

    tests = [
        (
            "tahoe_panobinostat",
            "Drug name: Panobinostat\n"
            "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
            "Concentration: 0.5 uM",
            genes_t,
            ctrl_t,
            base_t,
            tahoe_decoder,
        ),
        (
            "tahoe_hydrocortisone",
            "Drug name: Hydrocortisone\n"
            "Drug SMILES: C[C@]12CCC(=O)C=C1CC[C@@H]3[C@@H]2[C@H](O)C[C@]4(C)[C@H]3CC[C@]4(O)C(=O)CO\n"
            "Concentration: 1.0 uM",
            genes_t,
            ctrl_t,
            base_t,
            tahoe_decoder,
        ),
    ]

    # 若 controls_sample 含 k562，额外验证 CRISPR 知识图谱输入
    if "k562" in controls_all:
        k562_decoder, k562_md = load_local_decoder("k562")
        genes_k, ctrl_k, base_k = load_control_cell(controls_all, "k562", 0, k562_md)
        tests.append(
            (
                "k562_myc_kd",
                f"Gene knockdown: {kg['MYC'].strip()}",
                genes_k,
                ctrl_k,
                base_k,
                k562_decoder,
            )
        )

    summary = {
        "gpu": gpu_name,
        "total_vram_gb": round(total_vram_gb, 2),
        "model_load_sec": round(load_sec, 2),
        "static_vram_gb": round(alloc_gb, 2),
        "parse_decoder_genes": len(parse_md),
        "tests": [],
    }

    torch.cuda.reset_peak_memory_stats(0)
    for name, pert_text, g, c_expr, b_expr, dec in tests:
        prompt = build_prompt(pert_text, g, c_expr, b_expr)
        text, elapsed = generate_residuals(model, tokenizer, prompt, max_new_tokens=2048)
        pred_expr, pred_lfc, n_up, n_down = reconstruct(text, g, c_expr, b_expr, dec)
        peak_gb = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        print(
            f"[测试 {name}] 耗时: {elapsed:.1f}s | 峰值显存: {peak_gb:.2f} GB | "
            f"解析 +GENE: {n_up}, -GENE: {n_down} | LFC范围: [{pred_lfc.min():.3f}, {pred_lfc.max():.3f}]"
        )
        print(f"   输出前120字符: {text[:120]}")
        summary["tests"].append(
            {
                "name": name,
                "elapsed_sec": round(elapsed, 2),
                "peak_vram_gb": round(peak_gb, 2),
                "n_up_genes": n_up,
                "n_down_genes": n_down,
                "lfc_min": round(float(pred_lfc.min()), 4),
                "lfc_max": round(float(pred_lfc.max()), 4),
                "sample_tokens": text.split()[:20],
            }
        )

    out_path = OUTPUT_DIR / "smoke_test_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[完成] 冒烟测试报告已保存至: {out_path}")


if __name__ == "__main__":
    main()
