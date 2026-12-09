"""Zero-shot HellaSwag with the standard scoring protocol.

For every ending only the ending tokens are scored (log-likelihood of the ending
given the context). Reports
  acc       : ending with the highest total log-likelihood
  acc_norm  : ending with the highest log-likelihood per character
  legacy_acc : the protocol of the first draft (mean loss over context + ending,
               raw ctx field) on the first --legacy_limit examples, reported only
               to show how much of the earlier low number came from the protocol.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import torch
from datasets import load_dataset

from eval_common import MODEL_PATH, free_model, load_router_model


def preprocess(text):
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


@torch.no_grad()
def score_example(model, tok, ctx, endings, device):
    ctx_ids = tok(ctx).input_ids
    res = []
    for ending in endings:
        cont_ids = tok(" " + ending, add_special_tokens=False).input_ids
        ids = torch.tensor([ctx_ids + cont_ids], device=device)
        logits = model(input_ids=ids).logits[0, :-1].float()
        logp = torch.log_softmax(logits, dim=-1)
        tgt = ids[0, 1:]
        lp = logp.gather(1, tgt.unsqueeze(1)).squeeze(1)
        res.append((float(lp[len(ctx_ids) - 1 :].sum()), len(cont_ids), len(ending)))
    return res


@torch.no_grad()
def legacy_losses(model, tok, ctx_raw, endings, device):
    losses = []
    for ending in endings:
        inputs = tok(ctx_raw + " " + ending, return_tensors="pt").to(device)
        out = model(**inputs, labels=inputs["input_ids"])
        losses.append(float(out.loss.item()))
    return losses


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--router", choices=["original", "hard_topk", "credmoe"], required=True)
    p.add_argument("--model_name", type=str, default=MODEL_PATH)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--hard_checkpoint", type=str, default=None)
    p.add_argument("--credential_dim", type=int, default=64)
    p.add_argument("--top_k", type=int, default=4)
    p.add_argument("--mode", type=str, default="soft_topk")
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--legacy_limit", type=int, default=300)
    p.add_argument("--out_dir", type=str, default="/data/credmoe/outputs/audit")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ds = load_dataset("Rowan/hellaswag", split="validation")
    ds = ds.select(range(args.limit))
    t0 = time.time()
    model, tok = load_router_model(
        args.router, args.model_name, args.checkpoint, args.hard_checkpoint,
        args.credential_dim, args.top_k, args.mode, args.tau,
    )
    device = "cuda:0"
    n_acc = n_norm = n_leg = 0
    n_leg_total = 0
    for i, ex in enumerate(ds):
        ctx = ex["activity_label"] + ": " + ex["ctx_a"] + " " + ex["ctx_b"].capitalize()
        endings = [preprocess(e) for e in ex["endings"]]
        label = int(ex["label"])
        sc = score_example(model, tok, ctx, endings, device)
        n_acc += int(max(range(4), key=lambda j: sc[j][0]) == label)
        n_norm += int(max(range(4), key=lambda j: sc[j][0] / max(sc[j][2], 1)) == label)
        if i < args.legacy_limit:
            leg = legacy_losses(model, tok, ex["ctx"], ex["endings"], device)
            n_leg += int(leg.index(min(leg)) == label)
            n_leg_total += 1
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(ds)}  acc={n_acc / (i + 1):.4f} acc_norm={n_norm / (i + 1):.4f}"
                  f" legacy={n_leg / max(n_leg_total, 1):.4f}  ({time.time() - t0:.0f}s)", flush=True)
    del model
    free_model()
    report = {
        "name": args.name, "router": args.router, "n": len(ds),
        "acc": round(n_acc / len(ds), 4), "acc_correct": n_acc,
        "acc_norm": round(n_norm / len(ds), 4), "acc_norm_correct": n_norm,
        "legacy_protocol": {"n": n_leg_total, "acc": round(n_leg / max(n_leg_total, 1), 4), "correct": n_leg},
        "runtime_s": round(time.time() - t0),
    }
    with open(os.path.join(args.out_dir, f"{args.name}_hellaswag.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
