"""专家语义特化分析：CredMoE 凭证机制是否让路由体现可解释的语义分工。

方法：用几类语义明确的文本（数学/编程/历史/医学），前向 CredMoE，
收集每类文本在各专家上的累计分配权重，看不同语义是否路由到不同专家。
若专家分布随语义显著分化，说明凭证/key 机制捕捉了可解释的语义结构。

用法：
  python eval_expert_semantics.py \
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

CATEGORIES = {
    "math": [
        "The derivative of x squared is two x and the integral measures area under the curve.",
        "A prime number is divisible only by one and itself and two is the smallest prime.",
        "The probability of two independent events is the product of their probabilities.",
    ],
    "code": [
        "The function returns a sorted list after iterating over the array and comparing elements.",
        "The compiler checks variable types and raises an error when the syntax is invalid.",
        "A class encapsulates data and methods and the object instantiates the class definition.",
    ],
    "history": [
        "The Roman Empire fell in the fifth century after centuries of expansion and decline.",
        "The industrial revolution transformed manufacturing and urbanization in the nineteenth century.",
        "The treaty was signed after years of negotiation between the warring nations.",
    ],
    "medicine": [
        "The patient showed elevated blood pressure and the doctor prescribed medication for hypertension.",
        "The immune system produces antibodies to fight infection and protect the body.",
        "The surgeon performed the procedure under anesthesia and monitored the vital signs.",
    ],
}


def make_max_memory():
    n = torch.cuda.device_count()
    mm = {i: "17GiB" for i in range(n)}
    mm["cpu"] = "80GiB"
    return mm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="/data/models/Qwen1.5-MoE-A2.7B")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--credential_dim", type=int, default=64)
    p.add_argument("--top_k", type=int, default=4)
    p.add_argument("--mode", type=str, default="soft_topk")
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--out", type=str, default="./expert_semantics.json")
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

    layers = getattr(model, "model", model).layers

    # 对每类文本，汇总各专家的累计权重
    cat_loads = {}   # category -> [E] 累计权重
    for cat, texts in CATEGORIES.items():
        total = None
        for text in texts:
            inputs = tok(text, return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                model(**inputs, labels=inputs["input_ids"])
            for layer in layers:
                mlp = getattr(layer, "mlp", None)
                if mlp is not None and hasattr(mlp, "get_provenance"):
                    prov = mlp.get_provenance()  # [N, E]
                    if prov is not None:
                        load = prov.sum(dim=0).cpu()  # [E]
                        if total is None:
                            total = load
                        else:
                            total = total + load
        if total is not None:
            total = total / total.sum()  # 归一化
            cat_loads[cat] = total

    # 每类 top-5 专家
    report = {"categories": {}}
    for cat, load in cat_loads.items():
        top5 = load.topk(5)
        report["categories"][cat] = {
            "top5_experts": [int(x) for x in top5.indices],
            "top5_weights": [round(float(x), 4) for x in top5.values],
        }

    # 类别间分布的余弦相似度（越低=特化越明显）
    cats = list(cat_loads.keys())
    sims = []
    for i in range(len(cats)):
        for j in range(i + 1, len(cats)):
            a = cat_loads[cats[i]]
            b = cat_loads[cats[j]]
            cos = float((a * b).sum() / (a.norm() * b.norm() + 1e-12))
            sims.append((f"{cats[i]}-{cats[j]}", round(cos, 4)))
    report["inter_category_cosine_similarity"] = sims
    report["mean_similarity"] = round(sum(s for _, s in sims) / max(len(sims), 1), 4)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n报告已保存至 {args.out}")


if __name__ == "__main__":
    main()
