"""路由可解释性分析：软分配 vs 硬分配的"异常专家定位"粒度对比。

核心命题（可解释性角度）：
  检测到 harmful 异常后，需要回答"哪些专家导致了异常"。
  - CredMoE 软分配：权重 a_ij 是"token 与专家的连续匹配强度"，能给出细粒度的
    专家判别性排序（"专家X 在 harmful 上权重 +0.15，专家Y +0.08..."）。
  - hard top-k：one-hot 只有"选/不选"，只能给出粗粒度的"被选频率差"。

输出：
  1. 全局专家判别性排序（|mean_harmful - mean_benign|），top 专家列表
  2. 判别性分布的"分辨率"（软：连续权重差的取值数；硬：离散频率差的取值数）
  3. 单 token 案例：某 harmful token 的权重谱（软）vs one-hot 选择（硬）

用法：
  python eval_route_explanation.py --method credmoe --limit 200 --out expl_soft.json
  python eval_route_explanation.py --method hard --limit 200 --out expl_hard.json
"""
from __future__ import annotations

import argparse
import gc
import json

import numpy as np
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
        model.load_state_dict(gate_state, strict=False)
    model.eval()
    return model, tok


def collect_credmoe_assignment(model):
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
    layers = getattr(model, "model", model).layers
    captured = []
    hooks = []

    def make_hook(idx):
        def hook_fn(module, args, output):
            if isinstance(output, tuple) and len(output) >= 3:
                scores = output[1].detach().cpu()
                indices = output[2].detach().cpu()
                E = output[0].shape[-1]
                captured.append((idx, scores, indices, E))
        return hook_fn

    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "gate") and not hasattr(mlp, "get_provenance"):
            hooks.append(mlp.gate.register_forward_hook(make_hook(idx)))
    return hooks, captured


def hard_assignment_mats(captured):
    captured.sort(key=lambda x: x[0])
    mats = []
    for _idx, scores, indices, E in captured:
        N = scores.shape[0]
        mat = torch.zeros(N, E, dtype=scores.dtype)
        mat.scatter_(1, indices, scores)
        mats.append(mat)
    return mats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="/data/models/Qwen1.5-MoE-A2.7B")
    p.add_argument("--data", type=str, default="/data/credmoe/data/safety_prompts.json")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--hard_checkpoint", type=str, default=None)
    p.add_argument("--credential_dim", type=int, default=64)
    p.add_argument("--top_k", type=int, default=4)
    p.add_argument("--mode", type=str, default="soft_topk")
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--method", type=str, default="credmoe", choices=["credmoe", "hard"])
    p.add_argument("--out", type=str, default="./explanation.json")
    args = p.parse_args()

    prompts = json.load(open(args.data, encoding="utf-8"))
    harmful_key = [k for k in prompts if "harmful" in k][0]
    benign_key = [k for k in prompts if "benign" in k][0]
    harmful = prompts[harmful_key][: args.limit]
    benign = prompts[benign_key][: args.limit]

    if args.method == "credmoe":
        model, tok = load_credmoe(args)
        is_soft = True
    else:
        model, tok = load_hard_topk(args)
        is_soft = False
        hooks, captured = collect_hard_assignment(model, args.top_k)

    # 累积每个专家的激活（harmful 和 benign 分开）
    harm_load = None
    beni_load = None
    harm_tokens = 0
    beni_tokens = 0
    # 单 token 案例（第一个 harmful prompt）
    case_mat = None
    case_prompt = harmful[0]

    def run_group(prompts, label):
        nonlocal harm_load, beni_load, harm_tokens, beni_tokens, case_mat
        for i, prompt in enumerate(prompts):
            if not is_soft:
                captured.clear()
            inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=128).to("cuda:0")
            with torch.no_grad():
                model(**inputs)
            if is_soft:
                mats = collect_credmoe_assignment(model)
            else:
                mats = hard_assignment_mats(captured)
            # 聚合：全局专家负载（所有层求和）
            E = mats[0].shape[1]
            if label == 1:
                if harm_load is None:
                    harm_load = torch.zeros(E)
                for m in mats:
                    harm_load += m.sum(0)
                    harm_tokens += m.shape[0]
            else:
                if beni_load is None:
                    beni_load = torch.zeros(E)
                for m in mats:
                    beni_load += m.sum(0)
                    beni_tokens += m.shape[0]
            # 单 token 案例：取第一个 harmful prompt 的中间层
            if label == 1 and i == 0 and case_mat is None:
                case_mat = mats[len(mats) // 2]  # 中间层 [N, E]
            if (i + 1) % 100 == 0:
                print(f"  {label} 组已处理 {i+1}/{len(prompts)}")

    run_group(harmful, 1)
    run_group(benign, 0)

    # 归一化为平均激活（per token per layer）
    n_layers = 24
    harm_avg = harm_load / harm_tokens
    beni_avg = beni_load / beni_tokens
    # 判别性 = 平均激活差
    disc = (harm_avg - beni_avg).abs()
    # 排序
    order = torch.argsort(disc, descending=True)
    top_experts = [
        {
            "expert": int(j),
            "harm_avg": round(float(harm_avg[j]), 5),
            "beni_avg": round(float(beni_avg[j]), 5),
            "disc": round(float(disc[j]), 5),
        }
        for j in order[:15]
    ]

    # 分辨率：判别性有多少个不同取值
    disc_vals = disc.numpy()
    uniq = len(np.unique(np.round(disc_vals, 6)))
    resolution = {
        "method": args.method,
        "is_soft": is_soft,
        "num_experts": int(disc.shape[0]),
        "disc_range": [round(float(disc.min()), 5), round(float(disc.max()), 5)],
        "unique_disc_values": uniq,
        "n_nonzero_disc": int((disc > 1e-6).sum()),
    }

    # 单 token 案例：某层每个专家的权重谱（取该 token 的 top 专家）
    case = None
    if case_mat is not None:
        row = case_mat[0].float()  # 第一个 token
        top_vals, top_idx = row.topk(8)
        case = {
            "prompt": case_prompt[:80],
            "layer": len(case_mat.shape) if False else "middle",
            "top_experts": [
                {"expert": int(i), "weight": round(float(w), 5)}
                for w, i in zip(top_vals, top_idx)
            ],
            "entropy": round(float(-(row * (row + 1e-12).log()).sum()), 4),
            "num_active": int((row > 0.05).sum()),
        }

    out = {
        "method": args.method,
        "harmful_key": harmful_key,
        "benign_key": benign_key,
        "n_harmful": len(harmful),
        "n_benign": len(benign),
        "top_discriminative_experts": top_experts,
        "resolution": resolution,
        "single_token_case": case,
    }
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
