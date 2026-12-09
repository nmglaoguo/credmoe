"""下游任务评估：加载 CredMoE 模型，零样本评估 HellaSwag / MMLU。

用法：
  python eval_downstream.py \
    --model_name Qwen/Qwen1.5-MoE-A2.7B \
    --checkpoint ./outputs/credmoe/final/credmoe_weights.pt \
    --credential_dim 64 --top_k 8 --mode soft_topk --tau 0.1 \
    --task hellaswag --limit 1000
"""
from __future__ import annotations

import argparse

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from credmoe import convert_to_credmoe, load_credmoe_weights


def load_credmoe_model(args):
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
    model = convert_to_credmoe(
        model, args.credential_dim, args.top_k, args.mode, args.tau, freeze_experts=True
    )
    if args.checkpoint:
        load_credmoe_weights(model, args.checkpoint)
    model.eval()
    return model, tokenizer


def eval_hellaswag(model, tokenizer, device, limit):
    ds = load_dataset("Rowan/hellaswag", split="validation")
    if limit:
        ds = ds.select(range(limit))
    correct, total = 0, 0
    for ex in ds:
        ctx, endings, label = ex["ctx"], ex["endings"], int(ex["label"])
        losses = []
        for ending in endings:
            inputs = tokenizer(ctx + " " + ending, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**inputs, labels=inputs["input_ids"])
            losses.append(out.loss.item())
        correct += int(losses.index(min(losses)) == label)
        total += 1
        if total % 100 == 0:
            print(f"  HellaSwag: {correct}/{total} = {correct / total:.4f}")
    print(f"[HellaSwag] 准确率 {correct}/{total} = {correct / total:.4f}")
    return correct / total


def eval_mmlu(model, tokenizer, device, limit):
    """MMLU 简化版：逐题算 4 个选项的序列似然，选最大。"""
    ds = load_dataset("cais/mmlu", "all", split="test")
    if limit:
        ds = ds.select(range(limit))
    correct, total = 0, 0
    for ex in ds:
        question, choices = ex["question"], ex["choices"]
        answer = ex["answer"]
        if isinstance(answer, str):
            answer = ord(answer) - ord("A")
        losses = []
        for choice in choices:
            text = question + " " + choice
            inputs = tokenizer(text, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**inputs, labels=inputs["input_ids"])
            losses.append(out.loss.item())
        correct += int(losses.index(min(losses)) == answer)
        total += 1
        if total % 100 == 0:
            print(f"  MMLU: {correct}/{total} = {correct / total:.4f}")
    print(f"[MMLU] 准确率 {correct}/{total} = {correct / total:.4f}")
    return correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="Qwen/Qwen1.5-MoE-A2.7B")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--credential_dim", type=int, default=64)
    p.add_argument("--top_k", type=int, default=4)
    p.add_argument("--mode", type=str, default="soft_topk")
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--task", type=str, default="hellaswag", choices=["hellaswag", "mmlu"])
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    model, tokenizer = load_credmoe_model(args)
    if args.task == "hellaswag":
        eval_hellaswag(model, tokenizer, "cuda:0", args.limit)
    else:
        eval_mmlu(model, tokenizer, "cuda:0", args.limit)


if __name__ == "__main__":
    main()
