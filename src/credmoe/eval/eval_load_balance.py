"""负载均衡评测：CredMoE 软分配 vs hard top-k 硬分配的专家负载均衡对比。

衡量指标（越低越均衡，熵越高越均衡）：
- load_variance: 专家负载分布的方差
- max_min_ratio: 最忙/最闲专家负载比
- normalized_entropy: 归一化熵（1.0 = 完全均匀）

用法：
  python eval_load_balance.py \
    --model_name /data/models/Qwen1.5-MoE-A2.7B \
    --checkpoint /data/credmoe/outputs/credmoe_opt1/final/credmoe_weights.pt \
    --credential_dim 64 --top_k 4 --tau 0.5
"""
from __future__ import annotations

import argparse
import gc
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from credmoe import convert_to_credmoe, load_credmoe_weights


def make_max_memory():
    n = torch.cuda.device_count()
    mm = {i: "17GiB" for i in range(n)}
    mm["cpu"] = "80GiB"
    return mm


def load_credmoe(args):
    tok = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, trust_remote_code=True,
        low_cpu_mem_usage=True, device_map="auto", max_memory=make_max_memory(),
    )
    model = convert_to_credmoe(model, args.credential_dim, args.top_k, args.mode, args.tau, freeze_experts=True)
    if args.checkpoint:
        load_credmoe_weights(model, args.checkpoint)
    model.eval()
    return model, tok


def load_hard_topk(args):
    tok = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, trust_remote_code=True,
        low_cpu_mem_usage=True, device_map="auto", max_memory=make_max_memory(),
    )
    if args.hard_checkpoint:
        gate_state = torch.load(args.hard_checkpoint, map_location="cpu")
        missing, unexpected = model.load_state_dict(gate_state, strict=False)
        print(f"[hard] 加载训练后 gate 权重: missing={len(missing)}, unexpected={len(unexpected)}")
    model.eval()
    return model, tok


def collect_credmoe_assignment(model):
    """收集 CredMoE 各层的软分配权重 a_ij（[N, E]）。"""
    layers = getattr(model, "model", model).layers
    mats = []
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "get_provenance"):
            p = mlp.get_provenance()
            if p is not None:
                mats.append(p.detach().cpu())
    return mats


def collect_hard_assignment(model, top_k):
    """用 forward hook 收集 hard top-k 各层的 gate 输出 (logits, scores, indices)。"""
    layers = getattr(model, "model", model).layers
    captured = []
    hooks = []

    def make_hook(idx):
        def hook_fn(module, args, output):
            # Qwen2MoeTopKRouter.forward 返回 (router_logits, router_scores, router_indices)
            if isinstance(output, tuple) and len(output) >= 3:
                scores = output[1].detach().cpu()   # [N, k]
                indices = output[2].detach().cpu()  # [N, k]
                E = output[0].shape[-1]             # num_experts
                captured.append((idx, scores, indices, E))
        return hook_fn

    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "gate") and not hasattr(mlp, "get_provenance"):
            hooks.append(mlp.gate.register_forward_hook(make_hook(idx)))

    return hooks, captured


def hard_assignment_mats(captured):
    """从 captured 的 (scores, indices, E) 构建每层的 [N, E] 分配矩阵。"""
    mats = []
    for _idx, scores, indices, E in captured:
        N = scores.shape[0]
        mat = torch.zeros(N, E, dtype=scores.dtype)
        mat.scatter_(1, indices, scores)
        mats.append(mat)
    return mats


def balance_metrics(mats):
    if not mats:
        return None
    E = mats[0].shape[1]
    total_load = torch.zeros(E)
    total_tokens = 0
    for a in mats:
        total_load += a.sum(dim=0)
        total_tokens += a.shape[0]
    total_load = total_load / total_load.sum()  # 归一化负载分布
    uniform = 1.0 / E
    var = float(((total_load - uniform) ** 2).mean())
    max_min = float(total_load.max() / (total_load.min() + 1e-12))
    entropy = float(-(total_load * torch.log(total_load + 1e-12)).sum())
    max_entropy = float(torch.log(torch.tensor(E)))
    top3 = total_load.topk(3)
    bottom3 = total_load.topk(3, largest=False)
    return {
        "num_experts": E,
        "total_tokens": total_tokens,
        "load_variance": round(var, 6),
        "max_min_ratio": round(max_min, 3),
        "entropy": round(entropy, 4),
        "normalized_entropy": round(entropy / max_entropy, 4),
        "top3_load": [round(float(x), 4) for x in top3.values],
        "bottom3_load": [round(float(x), 4) for x in bottom3.values],
    }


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
    p.add_argument("--hard_checkpoint", type=str, default=None,
                   help="训练后的 hard top-k gate 权重（.pt），用于公平对比")
    p.add_argument("--only", type=str, default="both", choices=["credmoe", "hard", "both"])
    p.add_argument("--out", type=str, default="./load_balance_report.json")
    args = p.parse_args()

    results = {}

    # 1) CredMoE
    if args.only in ("credmoe", "both"):
        print("=== CredMoE 负载统计 ===")
        model, tok = load_credmoe(args)
        inputs = tok(args.prompt, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            model(**inputs, labels=inputs["input_ids"])
        cred_mats = collect_credmoe_assignment(model)
        cred_metrics = balance_metrics(cred_mats)
        print(json.dumps(cred_metrics, indent=2, ensure_ascii=False))
        results["credmoe"] = cred_metrics
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # 2) hard top-k
    if args.only in ("hard", "both"):
        print("=== hard top-k 负载统计 ===")
        model, tok = load_hard_topk(args)
        hooks, captured = collect_hard_assignment(model, args.top_k)
        inputs = tok(args.prompt, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            model(**inputs, labels=inputs["input_ids"])
        for h in hooks:
            h.remove()
        captured.sort(key=lambda x: x[0])
        hard_mats = hard_assignment_mats(captured)
        hard_metrics = balance_metrics(hard_mats)
        print(json.dumps(hard_metrics, indent=2, ensure_ascii=False))
        results["hard_topk"] = hard_metrics

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n报告已保存至 {args.out}")


if __name__ == "__main__":
    main()
