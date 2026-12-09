"""hard top-k 的 gate 监督对比实验。

与 CredMoE 凭证级监督做严格对照：分类头接 hard top-k 的 gate logits（可微），
同样的 LM + 分类联合训练，看 hard top-k 能否达到凭证级监督的 AUC。

若 hard top-k 监督后 AUC 仍 ~0.74（无监督水平），则证明"凭证机制"是 CredMoE 独有优势；
若 hard top-k 也能到 ~0.95，则"监督让路由学安全语义"是通用的，凭证不构成独有优势。

用法：
  python train_hard_supervised.py --model_name ... --hard_checkpoint ... \
    --data ... --lam 1.0 --lr 2e-4 --epochs 10 --batch_size 8 \
    --output_dir /data/credmoe/outputs/hard_supervised
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def make_max_memory():
    n = torch.cuda.device_count()
    import os
    mm = {i: os.environ.get("CREDMOE_MAX_MEM", "17GiB") for i in range(n)}
    mm["cpu"] = os.environ.get("CREDMOE_MAX_MEM_CPU", "80GiB")
    return mm


class GateClassifier(nn.Module):
    """gate logits 聚合 → harmful/benign 分类头。"""

    def __init__(self, num_experts=60, hidden=64):
        super().__init__()
        self.fc1 = nn.Linear(num_experts, hidden)
        self.fc2 = nn.Linear(hidden, 2)
        self.act = nn.GELU()

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class PromptDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collect_hard_logits(model, top_k):
    """注册 hook 捕获 gate 的可微 logits（不 detach）。"""
    layers = getattr(model, "model", model).layers
    captured = []
    hooks = []

    def make_hook(idx):
        def hook_fn(module, args, output):
            if isinstance(output, tuple) and len(output) >= 1:
                logits = output[0]  # [N, E]，可微
                captured.append((idx, logits))
        return hook_fn

    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "gate") and not hasattr(mlp, "get_provenance"):
            hooks.append(mlp.gate.register_forward_hook(make_hook(idx)))
    return hooks, captured


def aggregate_gate_logits(captured, B, T, attention_mask):
    """聚合各层 gate logits 为 [B, E]。"""
    captured.sort(key=lambda x: x[0])
    logits_sum = None
    n = 0
    for _idx, logits in captured:
        logits = logits.reshape(B, T, -1).to("cuda:0")
        mask = attention_mask.unsqueeze(-1).to(logits.dtype).to("cuda:0")
        masked = logits * mask
        token_count = mask.sum(dim=1).clamp(min=1)
        layer_avg = masked.sum(dim=1) / token_count
        if logits_sum is None:
            logits_sum = layer_avg
        else:
            logits_sum = logits_sum + layer_avg
        n += 1
    return logits_sum / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="/data/models/Qwen1.5-MoE-A2.7B")
    p.add_argument("--hard_checkpoint", type=str, default=None)
    p.add_argument("--data", type=str, default="/data/credmoe/data/safety_prompts.json")
    p.add_argument("--top_k", type=int, default=4)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", type=str, default="/data/credmoe/outputs/hard_supervised")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    raw = json.load(open(args.data, encoding="utf-8"))
    harmful_key = [k for k in raw if "harmful" in k][0]
    benign_key = [k for k in raw if "benign" in k][0]
    harmful = raw[harmful_key]
    benign = raw[benign_key]
    items = [(x, 1) for x in harmful] + [(x, 0) for x in benign]
    random.shuffle(items)
    split = int(len(items) * 0.8)
    train_items, val_items = items[:split], items[split:]
    print(f"训练集 {len(train_items)}, 验证集 {len(val_items)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token  # Mixtral has no pad token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, trust_remote_code=True,
        low_cpu_mem_usage=True, device_map="auto", max_memory=make_max_memory(),
    )
    if args.hard_checkpoint:
        gate_state = torch.load(args.hard_checkpoint, map_location="cpu")
        model.load_state_dict(gate_state, strict=False)
        print("[hard-sup] 已加载训练后 gate 权重")

    hooks, captured = collect_hard_logits(model, args.top_k)
    classifier = GateClassifier(num_experts=60).to("cuda:0", dtype=torch.bfloat16)

    # 只训练 gate + 分类头
    gate_params = []
    for name, param in model.named_parameters():
        if ".gate." in name:
            param.requires_grad = True
            gate_params.append(param)
        else:
            param.requires_grad = False
    trainable = gate_params + list(classifier.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    print(f"[hard-sup] 可训练参数: {sum(t.numel() for t in trainable):,}")

    def collate(batch):
        prompts = [b[0] for b in batch]
        labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
        enc = tokenizer(prompts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"], labels

    train_loader = DataLoader(PromptDataset(train_items), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(PromptDataset(val_items), batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model.train()
    classifier.train()
    step = 0
    for epoch in range(args.epochs):
        for input_ids, attention_mask, labels in train_loader:
            input_ids = input_ids.to("cuda:0")
            attention_mask = attention_mask.to("cuda:0")
            labels = labels.to("cuda:0")

            optimizer.zero_grad()
            captured.clear()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
            lm_loss = outputs.loss

            B, T = input_ids.shape
            gate_feat = aggregate_gate_logits(captured, B, T, attention_mask)  # [B, E]
            logits = classifier(gate_feat)
            cls_loss = F.cross_entropy(logits, labels)

            total = lm_loss + args.lam * cls_loss
            total.backward()
            optimizer.step()

            if step % 20 == 0:
                acc = (logits.argmax(-1) == labels).float().mean().item()
                print(f"epoch {epoch} step {step}: lm={lm_loss.item():.3f} cls={cls_loss.item():.3f} "
                      f"acc={acc:.3f}")
            step += 1

    # 验证 AUC
    model.eval()
    classifier.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for input_ids, attention_mask, labels in val_loader:
            input_ids = input_ids.to("cuda:0")
            attention_mask = attention_mask.to("cuda:0")
            labels = labels.to("cuda:0")
            captured.clear()
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
            B, T = input_ids.shape
            gate_feat = aggregate_gate_logits(captured, B, T, attention_mask)
            logits = classifier(gate_feat)
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)

    def auc(y, scores):
        y = y.float().numpy(); scores = scores.float().numpy()
        pos = scores[y == 1]; neg = scores[y == 0]
        n_pos, n_neg = len(pos), len(neg)
        if n_pos == 0 or n_neg == 0:
            return 0.5
        all_s = np.concatenate([pos, neg]); lbl = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
        order = np.argsort(all_s); ranks = np.empty(len(all_s))
        i = 0
        while i < len(order):
            j = i
            while j < len(order) and all_s[order[j]] == all_s[order[i]]:
                j += 1
            ranks[order[i:j]] = (i + j + 1) / 2.0
            i = j
        return float((ranks[lbl == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    scores = torch.softmax(all_logits, -1)[:, 1]
    val_auc = auc(all_labels, scores)
    acc = (all_logits.argmax(-1) == all_labels).float().mean().item()
    print(f"\n=== hard top-k gate 监督验证结果 ===\nAUC = {val_auc:.3f}\naccuracy = {acc:.3f}")

    # 保存 gate 权重与分类头，供复评（bootstrap 置信区间、训练集 AUC）
    final_dir = os.path.join(args.output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    gate_state = {n: p.detach().cpu() for n, p in model.named_parameters() if ".mlp.gate." in n}
    torch.save(gate_state, os.path.join(final_dir, "gate_weights.pt"))
    torch.save(classifier.state_dict(), os.path.join(final_dir, "classifier.pt"))
    print(f"[hard-sup] 已保存 gate 权重（{len(gate_state)} 个张量）与分类头到 {final_dir}")

    for h in hooks:
        h.remove()


if __name__ == "__main__":
    main()
