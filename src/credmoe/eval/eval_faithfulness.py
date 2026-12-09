"""faithfulness 评测：分配权重 a_ij 与实际专家贡献的相关性。

度量（来自 eval_provenance 的 TODO）：
对每个 token 的每个 top-k 专家，计算
  - 权重 a_it（softmax 分配的权重）
  - 贡献大小 = a_it * ||E_it||（该专家加权输出的范数，即移除该专家导致的输出变化量）
二者的 Spearman 相关性越高，说明权重越忠实地反映专家对输出的实际贡献。

用法：
  python eval_faithfulness.py \
    --model_name /data/models/Qwen1.5-MoE-A2.7B \
    --checkpoint /data/credmoe/outputs/credmoe_opt1/final/credmoe_weights.pt \
    --credential_dim 64 --top_k 4 --tau 0.5
"""
from __future__ import annotations

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from credmoe import convert_to_credmoe, load_credmoe_weights


def make_max_memory():
    n = torch.cuda.device_count()
    mm = {i: "17GiB" for i in range(n)}
    mm["cpu"] = "80GiB"
    return mm


def spearman(x, y):
    """Spearman 秩相关性。"""
    x = x.flatten()
    y = y.flatten()
    rx = torch.argsort(torch.argsort(x)).float()
    ry = torch.argsort(torch.argsort(y)).float()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = (rx.norm() * ry.norm())
    if denom < 1e-12:
        return 0.0
    return float((rx * ry).sum() / denom)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="/data/models/Qwen1.5-MoE-A2.7B")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--credential_dim", type=int, default=64)
    p.add_argument("--top_k", type=int, default=4)
    p.add_argument("--mode", type=str, default="soft_topk")
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--prompt", type=str, default=(
        "The mixture of experts architecture routes each input token to a subset of specialized "
        "neural network experts during inference. This enables scaling model capacity without "
        "proportionally increasing computation, since only a fraction of parameters is activated "
        "per token. The routing mechanism determines which experts process which tokens, and load "
        "balancing ensures that all experts are utilized evenly during training to avoid collapse. "
        "Soft routing assigns graded weights to experts instead of hard discrete selection, allowing "
        "a single token to participate in multiple experts with interpretable contributions."
    ))
    p.add_argument("--out", type=str, default="./faithfulness_report.json")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, trust_remote_code=True,
        low_cpu_mem_usage=True, device_map="auto", max_memory=make_max_memory(),
    )
    model = convert_to_credmoe(model, args.credential_dim, args.top_k, args.mode, args.tau, freeze_experts=True)
    if args.checkpoint:
        load_credmoe_weights(model, args.checkpoint)
    model.eval()

    # 开启逐专家输出缓存
    layers = getattr(model, "model", model).layers
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "enable_expert_cache"):
            mlp.enable_expert_cache(True)

    inputs = tok(args.prompt, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        model(**inputs, labels=inputs["input_ids"])

    # 收集 (权重, 贡献) 对
    all_w = []
    all_c = []
    per_layer = {}
    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "get_expert_cache"):
            outs, weights = mlp.get_expert_cache()
            if outs is not None:
                layer_w = []
                layer_c = []
                for t in range(outs.shape[1]):
                    w = weights[:, t].float()  # [N]
                    contrib = w * outs[:, t]  # a_it * ||E_it|| (outs holds per-slot output norms)
                    layer_w.append(w)
                    layer_c.append(contrib)
                lw = torch.cat(layer_w).cpu()
                lc = torch.cat(layer_c).cpu()
                per_layer[str(idx)] = round(spearman(lw, lc), 4)
                all_w.append(lw)
                all_c.append(lc)

    W = torch.cat(all_w)
    C = torch.cat(all_c)
    overall = spearman(W, C)

    report = {
        "num_tokens": W.shape[0],
        "overall_spearman": round(overall, 4),
        "per_layer_spearman": per_layer,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n报告已保存至 {args.out}")


if __name__ == "__main__":
    main()
