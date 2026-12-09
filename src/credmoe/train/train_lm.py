"""CredMoE 语言建模微调训练脚本（HF Trainer + DeepSpeed ZeRO-2）。

用法示例（8 卡）：
  deepspeed --num_gpus=8 train_lm.py \
    --model_name Qwen/Qwen1.5-MoE-A2.7B \
    --data_path /path/to/corpus.txt \
    --credential_dim 64 --top_k 8 --mode soft_topk --tau 0.1 \
    --output_dir ./outputs/credmoe \
    --per_device_train_batch_size 4 --learning_rate 1e-4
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

from credmoe import convert_to_credmoe, save_credmoe_weights


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--local_rank", type=int, default=-1, help="DeepSpeed local rank")
    p.add_argument("--model_name", type=str, default="/data/models/Qwen1.5-MoE-A2.7B")
    p.add_argument("--data_path", type=str, required=True, help="语料 txt/jsonl 路径")
    p.add_argument("--credential_dim", type=int, default=64)
    p.add_argument("--top_k", type=int, default=8)
    p.add_argument("--mode", type=str, default="soft_topk", choices=["soft_topk", "entmax", "sparsemax"])
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--output_dir", type=str, default="./outputs/credmoe")
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--per_device_train_batch_size", type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--num_train_epochs", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    # seed before the model is built, so that the random initialisation of the
    # credential encoder and keys depends on --seed (Trainer seeds only after init)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token  # Mixtral has no pad token

    # transformers 5.x 在 device_map 下合并 MoE 的 experts.gate_up_proj
    # （跨 safetensors 分片）需要额外 ~2GB 临时缓冲；多卡时 get_balanced_memory
    # 会给每卡满容量导致 OOM。这里用 max_memory 预留 headroom。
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

    # 替换为 CredMoE：冻结专家，仅训练凭证编码器 + 路由
    model = convert_to_credmoe(
        model,
        credential_dim=args.credential_dim,
        top_k=args.top_k,
        mode=args.mode,
        tau=args.tau,
        freeze_experts=True,
    )

    # 数据：本地文本 -> 流式 CLM
    raw = load_dataset("text", data_files=args.data_path)["train"]

    def tokenize(ex):
        return tokenizer(ex["text"], truncation=True, max_length=args.max_length)

    dataset = raw.map(tokenize, batched=True, remove_columns=["text"], num_proc=1)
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
        dataloader_num_workers=0,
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
    # 不保存整个 28GB 模型（单卡会 OOM）：专家权重沿用原始模型，
    # 只保存轻量的凭证编码器 + 路由权重（约 324 万参数）
    save_credmoe_weights(model, os.path.join(final_dir, "credmoe_weights.pt"))
    tokenizer.save_pretrained(final_dir)
    print(f"[CredMoE] 训练完成，凭证+路由权重保存至 {final_dir}")


if __name__ == "__main__":
    main()
