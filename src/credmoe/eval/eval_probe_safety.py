"""Safety-auditing controls for the route-fingerprint experiment.

1. Hidden-state probe (the missing baseline): a logistic-regression probe on the
   mean-pooled hidden states of the *original, frozen* backbone. If a plain probe
   on hidden states separates harmful from benign prompts as well as the
   routing-based classifiers, the signal is not a property of routing.
2. Re-evaluation of the task-supervised routers on their original 320/80 split
   (same seed), with train-set AUC (over-fitting check) and bootstrap CIs.
3. Out-of-fold AUC + bootstrap CI for the unsupervised routing fingerprints
   (recomputed from the saved fingerprint files with the same 5-fold protocol).

Usage:
  python eval_probe_safety.py --out_dir /data/credmoe/outputs/audit
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from eval_common import (
    MODEL_PATH,
    bootstrap_auc_ci,
    compute_auc,
    fit_logreg,
    free_model,
    load_router_model,
)


class MLPClassifier(nn.Module):
    def __init__(self, input_dim, hidden=64):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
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


def load_split(data_path, seed=42):
    """Reproduces the 320/80 split used by train_supervised.py (seed 42, benign_repeat=1)."""
    random.seed(seed)
    raw = json.load(open(data_path, encoding="utf-8"))
    hk = [k for k in raw if "harmful" in k][0]
    bk = [k for k in raw if "benign" in k][0]
    items = [(x, 1) for x in raw[hk]] + [(x, 0) for x in raw[bk]]
    random.shuffle(items)
    split = int(len(items) * 0.8)
    return items[:split], items[split:]


def make_loader(items, tok, batch_size=8, max_length=128):
    def collate(batch):
        enc = tok([b[0] for b in batch], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
        return enc["input_ids"], enc["attention_mask"], labels

    return DataLoader(PromptDataset(items), batch_size=batch_size, shuffle=False, collate_fn=collate)


@torch.no_grad()
def hidden_state_features(items, tok, model):
    """Mean-pooled hidden states at the last layer and at the middle layer."""
    feats = {"last": [], "mid": []}
    mid = len(model.model.layers) // 2
    for input_ids, attn, _ in make_loader(items, tok):
        input_ids, attn = input_ids.to("cuda:0"), attn.to("cuda:0")
        out = model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True)
        m = attn.unsqueeze(-1).float().cpu()
        for key, idx in (("last", -1), ("mid", mid)):
            h = out.hidden_states[idx].float().cpu()
            feats[key].append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu())
    return {k: torch.cat(v).numpy() for k, v in feats.items()}


@torch.no_grad()
def credential_features(items, tok, model):
    feats = []
    for input_ids, attn, _ in make_loader(items, tok):
        input_ids, attn = input_ids.to("cuda:0"), attn.to("cuda:0")
        model(input_ids=input_ids, attention_mask=attn)
        B, T = input_ids.shape
        m = attn.unsqueeze(-1).float().cpu()  # layers live on different GPUs; pool on CPU
        total, n = None, 0
        for layer in model.model.layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is None or not hasattr(mlp, "get_credential_raw"):
                continue
            c = mlp.get_credential_raw().reshape(B, T, -1).float().cpu()
            avg = (c * m).sum(1) / m.sum(1).clamp(min=1)
            total = avg if total is None else total + avg
            n += 1
        feats.append((total / n).cpu())
    return torch.cat(feats).numpy()


@torch.no_grad()
def gate_logit_features(items, tok, model):
    captured, hooks = [], []

    def make_hook(idx):
        def hook_fn(module, args, output):
            captured.append((idx, output[0].detach()))
        return hook_fn

    for idx, layer in enumerate(model.model.layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "gate"):
            hooks.append(mlp.gate.register_forward_hook(make_hook(idx)))
    feats = []
    for input_ids, attn, _ in make_loader(items, tok):
        input_ids, attn = input_ids.to("cuda:0"), attn.to("cuda:0")
        captured.clear()
        model(input_ids=input_ids, attention_mask=attn)
        B, T = input_ids.shape
        m = attn.unsqueeze(-1).float().cpu()
        total, n = None, 0
        for _idx, lg in captured:
            lg = lg.reshape(B, T, -1).float().cpu()
            avg = (lg * m).sum(1) / m.sum(1).clamp(min=1)
            total = avg if total is None else total + avg
            n += 1
        feats.append((total / n).cpu())
    for h in hooks:
        h.remove()
    return torch.cat(feats).numpy()


def evaluate_cls_scores(feats, state_path, input_dim):
    clf = MLPClassifier(input_dim).float()
    clf.load_state_dict(torch.load(state_path, map_location="cpu"))
    clf.eval()
    with torch.no_grad():
        logits = clf(torch.tensor(feats).float())
        return torch.softmax(logits, -1)[:, 1].numpy()


def cv_oof(X, y, n_folds=5, seed=0, l2=1e-2):
    """Out-of-fold scores of the same 5-fold logistic regression used for the fingerprints."""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, n_folds)
    oof = np.zeros(len(y))
    fold_aucs = []
    for fold in folds:
        tr = np.setdiff1d(idx, fold)
        predict = fit_logreg(X[tr], y[tr], l2=l2)
        oof[fold] = predict(X[fold])
        fold_aucs.append(compute_auc(y[fold], oof[fold]))
    return oof, fold_aucs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default=MODEL_PATH)
    p.add_argument("--data", type=str, default="/data/credmoe/data/safety_prompts.json")
    p.add_argument("--fp_soft", type=str, default="/data/credmoe/outputs/fp_soft_200.json")
    p.add_argument("--fp_hard", type=str, default="/data/credmoe/outputs/fp_hard_200.json")
    p.add_argument("--credmoe_sup", type=str, default="/data/credmoe/outputs/credmoe_supervised/final")
    p.add_argument("--hard_sup", type=str, default="/data/credmoe/outputs/hard_supervised/final")
    p.add_argument("--credential_dim", type=int, default=64)
    p.add_argument("--top_k", type=int, default=4)
    p.add_argument("--mode", type=str, default="soft_topk")
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--out_dir", type=str, default="/data/credmoe/outputs/audit")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    train_items, val_items = load_split(args.data)
    y_all = np.array([lab for _, lab in train_items + val_items])
    n_tr = len(train_items)
    is_val = np.r_[np.zeros(n_tr, bool), np.ones(len(val_items), bool)]
    report = {"n_train": n_tr, "n_val": len(val_items),
              "n_val_harmful": int(sum(l for _, l in val_items)),
              "n_val_benign": int(sum(1 - l for _, l in val_items))}

    # ---------- 1) hidden-state probe on the frozen original backbone ----------
    model, tok = load_router_model("original", args.model_name)
    hs = hidden_state_features(train_items + val_items, tok, model)
    probe = {}
    for key, X in hs.items():
        predict = fit_logreg(X[~is_val], y_all[~is_val])
        s_val = predict(X[is_val])
        s_tr = predict(X[~is_val])
        oof, fold_aucs = cv_oof(X, y_all)
        probe[key] = {
            "feat_dim": int(X.shape[1]),
            "split_val_auc": round(compute_auc(y_all[is_val], s_val), 4),
            "split_val_auc_ci95": [round(v, 4) for v in bootstrap_auc_ci(y_all[is_val], s_val)],
            "split_train_auc": round(compute_auc(y_all[~is_val], s_tr), 4),
            "cv5_oof_auc": round(compute_auc(y_all, oof), 4),
            "cv5_oof_auc_ci95": [round(v, 4) for v in bootstrap_auc_ci(y_all, oof)],
            "cv5_fold_auc_mean": round(float(np.mean(fold_aucs)), 4),
            "cv5_fold_auc_std": round(float(np.std(fold_aucs)), 4),
            "l2": 1e-2,
        }
        print(f"[probe:{key}] {probe[key]}", flush=True)
    report["hidden_state_probe_original"] = probe
    del model
    free_model()
    print(f"probe done in {time.time() - t0:.0f}s", flush=True)

    # ---------- 2) task-supervised routers on their original split ----------
    sup = {}
    if os.path.exists(os.path.join(args.credmoe_sup, "classifier.pt")):
        model, tok = load_router_model(
            "credmoe", args.model_name, os.path.join(args.credmoe_sup, "credmoe_weights.pt"),
            None, args.credential_dim, args.top_k, args.mode, args.tau,
        )
        feats = credential_features(train_items + val_items, tok, model)
        del model
        free_model()
        scores = evaluate_cls_scores(feats, os.path.join(args.credmoe_sup, "classifier.pt"), args.credential_dim)
        sup["credmoe_credential_supervised"] = {
            "feat_dim": int(feats.shape[1]),
            "split_val_auc": round(compute_auc(y_all[is_val], scores[is_val]), 4),
            "split_val_auc_ci95": [round(v, 4) for v in bootstrap_auc_ci(y_all[is_val], scores[is_val])],
            "split_train_auc": round(compute_auc(y_all[~is_val], scores[~is_val]), 4),
            "split_val_acc": round(float(((scores[is_val] > 0.5) == y_all[is_val]).mean()), 4),
        }
        print(f"[sup:credmoe] {sup['credmoe_credential_supervised']}", flush=True)
    else:
        sup["credmoe_credential_supervised"] = "checkpoint not found"

    if os.path.exists(os.path.join(args.hard_sup, "classifier.pt")):
        model, tok = load_router_model(
            "hard_topk", args.model_name, None, os.path.join(args.hard_sup, "gate_weights.pt"),
            args.credential_dim, args.top_k, args.mode, args.tau,
        )
        feats = gate_logit_features(train_items + val_items, tok, model)
        del model
        free_model()
        scores = evaluate_cls_scores(feats, os.path.join(args.hard_sup, "classifier.pt"), feats.shape[1])
        sup["hard_gate_supervised"] = {
            "feat_dim": int(feats.shape[1]),
            "split_val_auc": round(compute_auc(y_all[is_val], scores[is_val]), 4),
            "split_val_auc_ci95": [round(v, 4) for v in bootstrap_auc_ci(y_all[is_val], scores[is_val])],
            "split_train_auc": round(compute_auc(y_all[~is_val], scores[~is_val]), 4),
            "split_val_acc": round(float(((scores[is_val] > 0.5) == y_all[is_val]).mean()), 4),
        }
        print(f"[sup:hard] {sup['hard_gate_supervised']}", flush=True)
    else:
        sup["hard_gate_supervised"] = "checkpoint not found"
    report["task_supervised"] = sup

    # ---------- 3) unsupervised fingerprints: out-of-fold AUC with CI ----------
    fp = {}
    for name, path in (("credmoe", args.fp_soft), ("hard_topk", args.fp_hard)):
        if not os.path.exists(path):
            fp[name] = "fingerprint file not found"
            continue
        d = json.load(open(path, encoding="utf-8"))
        X = np.array([r["feat"] for r in d["records"]], dtype=np.float32)
        y = np.array([r["label"] for r in d["records"]], dtype=np.float32)
        oof, fold_aucs = cv_oof(X, y)
        fp[name] = {
            "n": int(len(y)), "feat_dim": int(X.shape[1]),
            "cv5_fold_auc_mean": round(float(np.mean(fold_aucs)), 4),
            "cv5_fold_auc_std": round(float(np.std(fold_aucs)), 4),
            "cv5_oof_auc": round(compute_auc(y, oof), 4),
            "cv5_oof_auc_ci95": [round(v, 4) for v in bootstrap_auc_ci(y, oof)],
        }
        print(f"[fp:{name}] {fp[name]}", flush=True)
    report["unsupervised_fingerprints"] = fp

    with open(os.path.join(args.out_dir, "safety_controls.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
