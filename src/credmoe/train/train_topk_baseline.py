"""Top-k 硬路由 baseline：冻结专家，只微调原始 Qwen 的 gate（router）。

与 CredMoE 用完全相同的数据与超参，公平对比 loss 与负载均衡。
"""
from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--local_rank", type=int, default=-1)
    p.add_argument("--model_name", type=str, default="/data/models/Qwen1.5-MoE-A2.7B")
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="./outputs/topk")
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--per_device_train_batch_size", type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--num_train_epochs", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reinit_gate", action="store_true",
                   help="随机初始化 gate（与 CredMoE 随机 router 公平对比）")
    p.add_argument("--renorm_topk", action="store_true",
                   help="消融：把 top-k 权重重新归一化到和为 1（骨干默认 norm_topk_prob=False，权重不归一化）")
    return p.parse_args()


def main():
    args = parse_args()
    # seed before the model is built, so that the random gate initialisation
    # depends on --seed (Trainer seeds only after init)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token  # Mixtral has no pad token

    # transformers 5.x 在 device_map 下合并 MoE 的 experts.gate_up_proj 需要额外
    # 临时缓冲，多卡满容量会 OOM；用 max_memory 预留 headroom。
    n_gpu = torch.cuda.device_count()
    max_memory = {i: os.environ.get("CREDMOE_MAX_MEM", "17GiB") for i in range(n_gpu)}
    max_memory["cpu"] = os.environ.get("CREDMOE_MAX_MEM_CPU", "80GiB")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="auto",
        max_memory=max_memory,
    )

    # 冻结全部，仅解冻各层 gate（原始 Top-k 硬路由）
    for p in model.parameters():
        p.requires_grad = False
    trainable = 0
    gate_names = []
    for name, param in model.named_parameters():
        if ".gate.weight" in name or name.endswith(".gate.bias"):
            param.requires_grad = True
            trainable += param.numel()
            gate_names.append(name)
    print(f"[Top-k] 解冻 gate 参数: {len(gate_names)} 个, 共 {trainable} 参数")
    if gate_names:
        print("[Top-k] 示例:", gate_names[:3])

    # 公平对比：随机初始化 gate（对齐 CredMoE 随机初始化的凭证编码器/路由）
    if args.reinit_gate:
        for name, param in model.named_parameters():
            if ".gate.weight" in name:
                torch.nn.init.xavier_uniform_(param.data)
        print("[Top-k] gate 已随机初始化（xavier_uniform）")

    # 消融：归一化 top-k 权重（骨干默认不归一化，权重之和 < 1）
    if args.renorm_topk:
        n_router = 0
        for layer in model.model.layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and hasattr(mlp, "gate") and hasattr(mlp.gate, "norm_topk_prob"):
                mlp.gate.norm_topk_prob = True
                n_router += 1
        print(f"[Top-k] 已对 {n_router} 个路由器启用 top-k 权重归一化")

    raw = load_dataset("text", data_files=args.data_path)["train"]

    def tokenize(ex):
        return tokenizer(ex["text"], truncation=True, max_length=args.max_length)

    dataset = raw.map(tokenize, batched=True, remove_columns=["text"])
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        seed=args.seed,
        data_seed=args.seed,
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    trainer.train()

    final_dir = os.path.join(args.output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    # 只保存 gate（router）权重，避免误存 experts.gate_up_proj 导致 16GB 文件
    gate_state = {n: p.detach().cpu() for n, p in model.named_parameters()
                  if ".gate.weight" in n or n.endswith(".gate.bias")}
    torch.save(gate_state, os.path.join(final_dir, "gate_weights.pt"))
    tokenizer.save_pretrained(final_dir)
    print(f"[Top-k] 训练完成，gate 权重保存至 {final_dir}")


if __name__ == "__main__":
    main()
