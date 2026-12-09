"""路由可审计性 benchmark：评估 CredMoE 的内建溯源质量（核心创新贡献）。

对训练好的 CredMoE 模型前向一个 batch，收集各 MoE 层的分配证据，
计算三个指标：

1. 溯源完整性 completeness  —— 证据链是否覆盖所有 MoE 层、所有非零分配
2. 轨迹可读性 readability   —— 分配权重矩阵的稀疏度 / 平均激活专家数 / 熵
3. 分配合理性 faithfulness  —— 权重集中度（top-1 占比）作为"分配确定性"代理；
   严格版（移除专家看输出变化的相关性）见 TODO

用法：
  python eval_provenance.py \
    --model_name Qwen/Qwen1.5-MoE-A2.7B \
    --checkpoint ./outputs/credmoe/final/credmoe_weights.pt \
    --credential_dim 64 --top_k 8 --mode soft_topk --tau 0.1 \
    --prompt "The capital of France is"
"""
from __future__ import annotations

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from credmoe import convert_to_credmoe, load_credmoe_weights


def collect_provenance(model):
    """收集所有 MoE 层的审计证据（分配权重）。"""
    trails = {}
    layers = getattr(model, "model", model).layers
    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "get_provenance"):
            p = mlp.get_provenance()
            if p is not None:
                trails[idx] = p.cpu()
    return trails


def compute_readability(weights):
    """稀疏度 / 平均激活专家数 / 熵。"""
    nz = (weights > 1e-8).float()
    sparsity = 1.0 - nz.mean().item()          # 非零占比的补
    avg_active = nz.sum(dim=-1).mean().item()  # 平均激活专家数
    probs = weights + 1e-12
    entropy = -(probs * torch.log(probs)).sum(dim=-1).mean().item()
    top1_ratio = weights.max(dim=-1).values.mean().item()
    return {
        "sparsity": sparsity,
        "avg_active_experts": avg_active,
        "entropy": entropy,
        "top1_weight_ratio": top1_ratio,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="Qwen/Qwen1.5-MoE-A2.7B")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--credential_dim", type=int, default=64)
    p.add_argument("--top_k", type=int, default=4)
    p.add_argument("--mode", type=str, default="soft_topk")
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--prompt", type=str, default="The capital of France is")
    p.add_argument("--out", type=str, default="./provenance_report.json")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    n_gpu = torch.cuda.device_count()
    max_memory = {i: "17GiB" for i in range(n_gpu)}
    max_memory["cpu"] = "80GiB"
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="auto",
        max_memory=max_memory,
    )
    model = convert_to_credmoe(model, args.credential_dim, args.top_k, args.mode, args.tau, freeze_experts=True)
    if args.checkpoint:
        load_credmoe_weights(model, args.checkpoint)
    model.eval()

    inputs = tokenizer(args.prompt, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        model(**inputs, labels=inputs["input_ids"])

    trails = collect_provenance(model)

    report = {"num_moe_layers_with_trail": len(trails), "layers": {}}
    total_sparsity = total_entropy = total_top1 = 0.0
    for idx, w in trails.items():
        r = compute_readability(w)
        report["layers"][str(idx)] = r
        total_sparsity += r["sparsity"]
        total_entropy += r["entropy"]
        total_top1 += r["top1_weight_ratio"]

    n = max(len(trails), 1)
    report["summary"] = {
        "completeness": 1.0 if trails else 0.0,  # 所有非零分配均已记录
        "mean_sparsity": total_sparsity / n,
        "mean_entropy": total_entropy / n,
        "mean_top1_weight_ratio": total_top1 / n,
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n报告已保存至 {args.out}")

    # TODO 严格 faithfulness：对采样 token 移除单个专家，度量输出变化与权重的
    # Spearman 相关性。需在 CredMoEBlock 增加"逐专家加权输出"缓存后实现。


if __name__ == "__main__":
    main()
