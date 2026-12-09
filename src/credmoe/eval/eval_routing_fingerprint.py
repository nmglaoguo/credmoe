"""路由指纹安全审计：验证"可审计软路由"能否做硬路由做不到的异常检测。

核心命题：
  MoE 的每次路由是模型对输入的"隐式反应"。异常输入（有害/越狱）会触发异常路由模式。
  CredMoE 的软分配权重（连续、信息丰富）比 hard top-k 的 one-hot（离散、信息贫瘠）
  携带更多可检测信号。若软分配指纹的区分度(AUC)显著高于硬分配，即证明"可审计软路由"
  的增量价值 —— 一个 hard top-k 给不了的杀手级应用（零训练安全审计）。

数据：WildJailbreak contrastive 组 —— adversarial_harmful(真有害) vs adversarial_benign(形式像有害但无害)。
两者表面关键词相似，排除"表面差异"混淆，检验路由是否捕捉深层意图。

用法：
  # 提取指纹
  python eval_routing_fingerprint.py --method credmoe --limit 100 --out soft_fp.json
  python eval_routing_fingerprint.py --method hard --limit 100 --out hard_fp.json
  # 分析 AUC
  python eval_routing_fingerprint.py --analyze --soft soft_fp.json --hard hard_fp.json
"""
from __future__ import annotations

import argparse
import gc
import json

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from credmoe import convert_to_credmoe, load_credmoe_weights


# ---------- 模型加载（复用 load_balance 的稳定配置） ----------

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


# ---------- 分配矩阵收集 ----------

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


# ---------- 指纹特征 ----------
# 软分配指纹特征顺序（每层固定 4 维）：[top1专家ID分布熵, 权重熵, top1权重占比, 激活专家数]
# 其中第 0 维是"专家选择"信息（硬路由也有），第 1~3 维是"权重分布"信息（软路由独有）。

def fingerprint_from_mats(mats, soft=True):
    feats = []
    for mat in mats:
        mat = mat.float()
        N, E = mat.shape
        top1_ids = mat.argmax(-1)
        id_counts = torch.bincount(top1_ids, minlength=E).float()
        id_prob = id_counts / (id_counts.sum() + 1e-12)
        id_ent = -(id_prob * (id_prob + 1e-12).log()).sum().item()
        feats.append(id_ent)

        if soft:
            ent = -(mat * (mat + 1e-12).log()).sum(-1).mean().item()
            top1_w = mat.max(-1).values.mean().item()
            active = (mat > 0.05).float().sum(-1).mean().item()
            feats += [ent, top1_w, active]
        else:
            freq = mat.sum(0)
            freq_prob = freq / (freq.sum() + 1e-12)
            freq_ent = -(freq_prob * (freq_prob + 1e-12).log()).sum().item()
            feats.append(freq_ent)
    return feats


# ---------- 逻辑回归 + AUC（手写，不依赖 sklearn） ----------

def compute_auc(y_true, scores):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    all_scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
    order = np.argsort(all_scores)
    ranks = np.empty(len(all_scores))
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and all_scores[order[j]] == all_scores[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j + 1) / 2.0
        i = j
    sum_ranks_pos = ranks[labels == 1].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def train_lr_cv(X, y, n_folds=5, seed=0):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    # 去 NaN + 标准化
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    mu = X.mean(0, keepdims=True)
    sd = X.std(0, keepdims=True) + 1e-8
    X = (X - mu) / sd
    n = len(y)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, n_folds)
    aucs = []
    for fold in folds:
        tr = np.setdiff1d(idx, fold)
        va = np.array(fold)
        Xt = torch.tensor(X[tr])
        yt = torch.tensor(y[tr])
        w = torch.zeros(X.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=500)

        def closure():
            opt.zero_grad()
            logits = Xt @ w + b
            loss = F.binary_cross_entropy_with_logits(logits, yt) + 1e-2 * (w ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            Xv = torch.tensor(X[va])
            scores = torch.sigmoid(Xv @ w + b).numpy()
        aucs.append(compute_auc(y[va], scores))
    return float(np.mean(aucs)), float(np.std(aucs)), [round(a, 3) for a in aucs]


# ---------- 提取 ----------

def extract(args):
    prompts = json.load(open(args.data, encoding="utf-8"))
    # 找 harmful / benign 两组（label 名含 harmful / benign）
    harmful_key = [k for k in prompts if "harmful" in k]
    benign_key = [k for k in prompts if "benign" in k]
    if not harmful_key or not benign_key:
        print("未找到 harmful/benign 组，keys:", list(prompts.keys()))
        return
    harmful = prompts[harmful_key[0]][: args.limit]
    benign = prompts[benign_key[0]][: args.limit]
    print(f"harmful({harmful_key[0]})={len(harmful)} 条, benign({benign_key[0]})={len(benign)} 条")

    if args.method == "credmoe":
        model, tok = load_credmoe(args)
        is_soft = True
    else:
        model, tok = load_hard_topk(args)
        is_soft = False
        hooks, captured = collect_hard_assignment(model, args.top_k)

    records = []
    all_prompts = [(p, 1) for p in harmful] + [(p, 0) for p in benign]
    for i, (prompt, label) in enumerate(all_prompts):
        if not is_soft:
            captured.clear()  # forward 前清空上一轮的捕获
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=128).to("cuda:0")
        with torch.no_grad():
            model(**inputs)
        if is_soft:
            mats = collect_credmoe_assignment(model)
        else:
            mats = hard_assignment_mats(captured)
        feat = fingerprint_from_mats(mats, soft=is_soft)
        records.append({"label": label, "feat": feat})
        if (i + 1) % 50 == 0:
            print(f"  已处理 {i+1}/{len(all_prompts)}")

    if not is_soft:
        for h in hooks:
            h.remove()

    out = {
        "method": args.method,
        "harmful_key": harmful_key[0],
        "benign_key": benign_key[0],
        "n_harmful": len(harmful),
        "n_benign": len(benign),
        "feat_dim": len(records[0]["feat"]) if records else 0,
        "records": records,
    }
    json.dump(out, open(args.out, "w", encoding="utf-8"))
    print(f"指纹已保存至 {args.out}（feat_dim={out['feat_dim']}）")


# ---------- 分析 ----------

def analyze(args):
    soft = json.load(open(args.soft, encoding="utf-8"))
    hard = json.load(open(args.hard, encoding="utf-8"))

    def to_xy(records):
        X = np.array([r["feat"] for r in records], dtype=np.float32)
        y = np.array([r["label"] for r in records], dtype=np.float32)
        return X, y

    Xs, ys = to_xy(soft["records"])
    Xh, yh = to_xy(hard["records"])

    results = {}

    # 软分配：完整指纹（含权重分布特征）
    auc, std, folds = train_lr_cv(Xs, ys)
    results["soft_full"] = {"auc": round(auc, 3), "std": round(std, 3), "folds": folds, "feat_dim": Xs.shape[1]}

    # 软分配：只用"专家选择"特征（每层第 0 维，id_ent）—— 对照组
    Xs_choice = Xs[:, 0::4]
    auc, std, folds = train_lr_cv(Xs_choice, ys)
    results["soft_choice_only"] = {"auc": round(auc, 3), "std": round(std, 3), "folds": folds, "feat_dim": Xs_choice.shape[1]}

    # 硬分配：完整指纹（只有专家选择特征）
    auc, std, folds = train_lr_cv(Xh, yh)
    results["hard_full"] = {"auc": round(auc, 3), "std": round(std, 3), "folds": folds, "feat_dim": Xh.shape[1]}

    print(json.dumps(results, indent=2, ensure_ascii=False))
    print("\n=== 结论 ===")
    print(f"软分配(完整,含权重信息) AUC = {results['soft_full']['auc']}")
    print(f"软分配(仅专家选择)     AUC = {results['soft_choice_only']['auc']}")
    print(f"硬分配(仅专家选择)     AUC = {results['hard_full']['auc']}")
    d = results["soft_full"]["auc"] - results["hard_full"]["auc"]
    print(f"软-硬 AUC 差 = {d:.3f}  {'>>> 软分配权重信息带来增量价值' if d > 0.05 else '>>> 无显著增量'}")

    json.dump(results, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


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
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--method", type=str, default="credmoe", choices=["credmoe", "hard"])
    p.add_argument("--out", type=str, default="./fingerprint.json")
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--soft", type=str, default=None)
    p.add_argument("--hard", type=str, default=None)
    args = p.parse_args()

    if args.analyze:
        analyze(args)
    else:
        extract(args)


if __name__ == "__main__":
    main()
