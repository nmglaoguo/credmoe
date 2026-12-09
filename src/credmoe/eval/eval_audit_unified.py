"""Unified route-audit evaluation for any router (original / hard top-k / CredMoE).

On a fixed held-out slice of Wikitext-103 (never used for router training) it
computes, with identical code for every router:
  1. held-out language-modeling loss / perplexity
  2. routing statistics per layer (completeness, sparsity, active experts,
     top-1 weight share, entropy)
  3. expert load balance
  4. weight-vs-contribution faithfulness (weights a_ij versus the exact
     contributions a_ij * ||E_j(h_i)|| that the router actually mixes)
  5. an audit-trail dump (tokens x layers x experts) for one sample sentence

Usage (one router per invocation):
  python eval_audit_unified.py --name original --router original
  python eval_audit_unified.py --name hard_topk --router hard_topk \
      --hard_checkpoint /data/credmoe/outputs/topk_reinit_3ep/final/gate_weights.pt
  python eval_audit_unified.py --name credmoe --router credmoe \
      --checkpoint /data/credmoe/outputs/credmoe_opt1/final/credmoe_weights.pt --tau 0.5
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from eval_common import (
    MODEL_PATH,
    RouterCollector,
    faithfulness_stats,
    free_model,
    layer_audit_stats,
    load_router_model,
    row_spearman,
    spearman,
)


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
    p.add_argument("--val_file", type=str, default="/data/credmoe/data/wikitext103.txt")
    p.add_argument("--skip", type=int, default=40000, help="held-out chunks start after the 40K training chunks")
    p.add_argument("--n_seqs", type=int, default=64)
    p.add_argument("--n_faith", type=int, default=16, help="sequences used for the (costlier) faithfulness metrics")
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument(
        "--trail_text",
        default=(
            "The mixture of experts architecture routes each input token to a small subset of expert "
            "networks during inference , which allows the model to scale its total number of parameters "
            "without increasing the computation per token ."
        ),
    )
    p.add_argument("--out_dir", type=str, default="/data/credmoe/outputs/audit")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    lines = open(args.val_file, encoding="utf-8").read().splitlines()
    heldout = lines[args.skip : args.skip + args.n_seqs]
    if len(heldout) != args.n_seqs:
        raise RuntimeError("not enough held-out chunks")

    t0 = time.time()
    model, tok = load_router_model(
        args.router, args.model_name, args.checkpoint, args.hard_checkpoint,
        args.credential_dim, args.top_k, args.mode, args.tau,
    )
    coll = RouterCollector(model, args.router)
    print(f"[{args.name}] model ready in {time.time() - t0:.0f}s, MoE layers = {len(coll.moe_layers)}", flush=True)

    nll_sum, n_tok = 0.0, 0
    layer_w, layer_c = {}, {}
    for si, line in enumerate(heldout):
        enc = tok(line, truncation=True, max_length=args.max_length, return_tensors="pt").to("cuda:0")
        need = si < args.n_faith
        coll.begin(need)
        with torch.no_grad():
            out = model(input_ids=enc["input_ids"], labels=enc["input_ids"])
        coll.finish()
        T = enc["input_ids"].shape[1]
        nll_sum += float(out.loss.item()) * (T - 1)
        n_tok += T - 1
        for idx, rec in coll.records.items():
            layer_w.setdefault(idx, []).append(rec["weights"])
            if need:
                if rec["contrib"] is None:
                    raise RuntimeError("contributions were not collected")
                layer_c.setdefault(idx, []).append(rec["contrib"])
        if (si + 1) % 8 == 0:
            print(f"  seq {si + 1}/{len(heldout)}  running loss {nll_sum / n_tok:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    val_loss = nll_sum / n_tok
    report = {
        "name": args.name,
        "router": args.router,
        "heldout": {"file": args.val_file, "skip": args.skip, "n_seqs": args.n_seqs,
                    "max_length": args.max_length, "n_tokens": n_tok},
        "val_loss": round(val_loss, 4),
        "val_perplexity": round(math.exp(val_loss), 2),
    }

    # ---- per-layer statistics -------------------------------------------------
    per_layer = {}
    load_total = None
    maxmin_per_layer = []
    for idx in sorted(layer_w):
        W = torch.cat(layer_w[idx])  # [N, E]
        st = layer_audit_stats(W, args.top_k)
        load = W.sum(dim=0)
        load_n = load / load.sum()
        ent = float(-(load_n * (load_n + 1e-12).log()).sum())
        st["load_entropy_norm"] = round(ent / math.log(W.shape[1]), 4)
        st["load_max_min_ratio"] = round(float(load.max() / (load.min() + 1e-12)), 3)
        maxmin_per_layer.append(st["load_max_min_ratio"])
        load_total = load_n if load_total is None else load_total + load_n
        if idx in layer_c:
            Wf = torch.cat(layer_w[idx][: args.n_faith])
            Cf = torch.cat(layer_c[idx])
            st["faithfulness"] = faithfulness_stats(Wf, Cf, args.top_k)
        per_layer[str(idx)] = st
    report["per_layer"] = per_layer

    Wall = torch.cat([torch.cat(layer_w[idx]) for idx in sorted(layer_w)])
    summary = layer_audit_stats(Wall, args.top_k)
    E = Wall.shape[1]
    load_mean = load_total / len(layer_w)
    entropy = float(-(load_mean * (load_mean + 1e-12).log()).sum())
    summary["load_entropy_norm"] = round(entropy / math.log(E), 4)
    summary["load_max_min_ratio"] = round(float(load_mean.max() / (load_mean.min() + 1e-12)), 3)
    summary["load_max_min_ratio_layer_median"] = round(float(np.median(maxmin_per_layer)), 3)
    report["summary"] = summary

    # ---- overall faithfulness (pooled over layers, faith sequences only) -------
    wa_all, ca_all, tv_all, within_all, top1_all = [], [], [], [], []
    for idx in sorted(layer_c):
        Wf = torch.cat(layer_w[idx][: args.n_faith])
        Cf = torch.cat(layer_c[idx])
        k = min(args.top_k, Wf.shape[1])
        wa, ix = Wf.topk(k, dim=-1)
        ua = wa / (wa.sum(dim=-1, keepdim=True) + 1e-20)
        ca = Cf.gather(1, ix)
        share = ca / (ca.sum(dim=-1, keepdim=True) + 1e-20)
        wa_all.append(wa.reshape(-1))
        ca_all.append(ca.reshape(-1))
        within_all.append(row_spearman(wa, ca))
        top1_all.append(wa.argmax(-1) == ca.argmax(-1))
        tv_all.append(0.5 * (ua - share).abs().sum(-1))
    wa_all = torch.cat(wa_all)
    ca_all = torch.cat(ca_all)
    per_layer_rho = [per_layer[str(i)]["faithfulness"]["spearman_within_token"] for i in sorted(layer_c)]
    report["faithfulness"] = {
        "n_sequences": args.n_faith,
        "n_token_expert_pairs": int(wa_all.numel()),
        "spearman_pooled": round(spearman(wa_all, ca_all), 4),
        "spearman_within_token": round(float(torch.cat(within_all).mean()), 4),
        "spearman_within_token_min_layer": round(min(per_layer_rho), 4),
        "spearman_within_token_max_layer": round(max(per_layer_rho), 4),
        "top1_agreement": round(float(torch.cat(top1_all).float().mean()), 4),
        "top1_agreement_chance": round(1.0 / args.top_k, 4),
        "mean_total_variation_gap": round(float(torch.cat(tv_all).mean()), 4),
    }
    del Wall, wa_all, ca_all

    # ---- audit-trail dump for one sentence (reuses the loaded model) ----------
    coll.begin(True)
    enc = tok(args.trail_text, return_tensors="pt").to("cuda:0")
    coll.begin(True)
    with torch.no_grad():
        model(input_ids=enc["input_ids"])
    coll.finish()
    coll.remove()
    tokens = [tok.decode([t]) for t in enc["input_ids"][0].tolist()]
    ids = sorted(coll.records)
    trail_w = torch.stack([coll.records[i]["weights"] for i in ids]).numpy().astype(np.float16)  # [L, T, E]
    trail_c = torch.stack([coll.records[i]["contrib"] for i in ids]).numpy().astype(np.float16)
    np.savez_compressed(
        os.path.join(args.out_dir, f"{args.name}_trail.npz"),
        tokens=np.array(tokens, dtype=object), weights=trail_w, contributions=trail_c,
        layers=np.array(ids), text=args.trail_text,
    )
    del coll, model
    free_model(None)

    out = os.path.join(args.out_dir, f"{args.name}_audit.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: report[k] for k in ("val_loss", "val_perplexity", "summary", "faithfulness")}, indent=2))
    print(f"[{args.name}] done in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
