"""CredMoE-S 监督训练：给路由加"安全分类"辅助损失，让路由谱可区分 harmful/benign。

训练目标：L = L_LM + λ·L_cls
  - L_LM：语言建模损失（保持路由能力）
  - L_cls：路由谱 → 分类头 → harmful/benign 交叉熵（迫使路由谱分离）

关键：L_cls 梯度经"路由谱 → 分配权重 a_ij → router 参数"反传，
让 router 学到"安全语义分工"。冻结专家，只训练 router + 凭证编码器 + 分类头。

用法：
  python train_supervised.py \
    --model_name /data/models/Qwen1.5-MoE-A2.7B \
    --checkpoint /data/credmoe/outputs/credmoe_opt1/final/credmoe_weights.pt \
    --data /data/credmoe/data/safety_prompts.json \
    --credential_dim 64 --top_k 4 --tau 0.5 \
    --lam 1.0 --lr 2e-4 --epochs 5 --batch_size 8 \
    --output_dir /data/credmoe/outputs/credmoe_supervised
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

from credmoe import convert_to_credmoe, load_credmoe_weights, save_credmoe_weights


def make_max_memory():
    n = torch.cuda.device_count()
    import os
    mm = {i: os.environ.get("CREDMOE_MAX_MEM", "17GiB") for i in range(n)}
    mm["cpu"] = os.environ.get("CREDMOE_MAX_MEM_CPU", "80GiB")
    return mm


class SafetyClassifier(nn.Module):
    """凭证聚合 → harmful/benign 分类头。"""

    def __init__(self, input_dim=64, hidden=64):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, 2)
        self.act = nn.GELU()

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class PromptDataset(Dataset):
    def __init__(self, items):
        self.items = items  # [(prompt, label), ...]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def aggregate_credential(model, B, T, attention_mask):
    """聚合各层可微凭证向量为 prompt 级凭证 [B, d_c]（对凭证编码器参数可微）。"""
    layers = getattr(model, "model", model).layers
    cred_sum = None
    n_layers = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "get_credential_raw"):
            c = mlp.get_credential_raw()
            if c is None:
                continue
            c = c.reshape(B, T, -1).to("cuda:0")  # [B, T, d_c]
            mask = attention_mask.unsqueeze(-1).to(c.dtype).to("cuda:0")  # [B, T, 1]
            masked = c * mask
            token_count = mask.sum(dim=1).clamp(min=1)  # [B, 1]
            layer_avg = masked.sum(dim=1) / token_count  # [B, d_c]
            if cred_sum is None:
                cred_sum = layer_avg
            else:
                cred_sum = cred_sum + layer_avg
            n_layers += 1
    if cred_sum is None:
        raise RuntimeError("未收集到任何层的可微凭证")
    return cred_sum / max(n_layers, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="/data/models/Qwen1.5-MoE-A2.7B")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--data", type=str, default="/data/credmoe/data/safety_prompts.json")
    p.add_argument("--credential_dim", type=int, default=64)
    p.add_argument("--top_k", type=int, default=4)
    p.add_argument("--mode", type=str, default="soft_topk")
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--benign_repeat", type=int, default=6, help="benign 过采样倍数（缓解类别不平衡）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", type=str, default="/data/credmoe/outputs/credmoe_supervised")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 1) 数据：harmful(1) + benign(0)，benign 过采样
    raw = json.load(open(args.data, encoding="utf-8"))
    harmful_key = [k for k in raw if "harmful" in k][0]
    benign_key = [k for k in raw if "benign" in k][0]
    harmful = raw[harmful_key]
    benign = raw[benign_key]
    items = [(x, 1) for x in harmful] + [(x, 0) for x in (benign * args.benign_repeat)]
    random.shuffle(items)
    # 留出 20% 做验证
    split = int(len(items) * 0.8)
    train_items, val_items = items[:split], items[split:]
    print(f"训练集 {len(train_items)} 条, 验证集 {len(val_items)} 条 (harmful {len(harmful)}, benign {len(benign)}×{args.benign_repeat})")

    # 2) 模型
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token  # Mixtral has no pad token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, trust_remote_code=True,
        low_cpu_mem_usage=True, device_map="auto", max_memory=make_max_memory(),
    )
    model = convert_to_credmoe(model, args.credential_dim, args.top_k, args.mode, args.tau, freeze_experts=True)
    if args.checkpoint:
        load_credmoe_weights(model, args.checkpoint)
        print("[CredMoE-S] 已加载预训练 router 权重")

    classifier = SafetyClassifier(input_dim=args.credential_dim).to("cuda:0", dtype=torch.bfloat16)

    # 3) 优化器：router + 凭证编码器（requires_grad=True）+ 分类头
    trainable = [param for name, param in model.named_parameters() if param.requires_grad]
    trainable += list(classifier.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    n_train = sum(t.numel() for t in trainable)
    print(f"[CredMoE-S] 可训练参数: {n_train:,}")

    # 4) 训练循环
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

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
            lm_loss = outputs.loss

            B, T = input_ids.shape
            cred = aggregate_credential(model, B, T, attention_mask)  # [B, d_c]
            logits = classifier(cred)
            cls_loss = F.cross_entropy(logits, labels)

            total = lm_loss + args.lam * cls_loss
            total.backward()
            optimizer.step()

            if step % 20 == 0:
                acc = (logits.argmax(-1) == labels).float().mean().item()
                print(f"epoch {epoch} step {step}: lm={lm_loss.item():.3f} cls={cls_loss.item():.3f} "
                      f"acc={acc:.3f} total={total.item():.3f}")
            step += 1

    # 5) 验证集 AUC
    model.eval()
    classifier.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for input_ids, attention_mask, labels in val_loader:
            input_ids = input_ids.to("cuda:0")
            attention_mask = attention_mask.to("cuda:0")
            labels = labels.to("cuda:0")
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
            B, T = input_ids.shape
            cred = aggregate_credential(model, B, T, attention_mask)
            logits = classifier(cred)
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
    print(f"\n=== 验证集结果 ===\nAUC = {val_auc:.3f}\naccuracy = {acc:.3f}")

    # 6) 保存 router + 分类头
    os.makedirs(os.path.join(args.output_dir, "final"), exist_ok=True)
    save_credmoe_weights(model, os.path.join(args.output_dir, "final", "credmoe_weights.pt"))
    torch.save(classifier.state_dict(), os.path.join(args.output_dir, "final", "classifier.pt"))
    print(f"已保存至 {args.output_dir}/final/")


if __name__ == "__main__":
    main()
