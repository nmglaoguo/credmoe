"""Causal validation of routing records.

The faithfulness metrics of the audit protocol compare recorded weights with the
contributions a_ij * ||E_j(h_i)|| at the layer output. This script asks whether
either quantity predicts what actually happens to the model's prediction when an
expert is removed.

For a held-out sequence, for every MoE layer l, every slot t (the t-th largest
expert of each token) and a set of token positions p, the weight of the slot-t
expert of position p at layer l is set to zero (only for that position, no
renormalisation) and the change of the next-token loss at position p is
measured against a null forward pass of the same batch shape (the bf16 forward is not
invariant to the batch shape). The recorded weight, the expert output norm and the contribution are
then compared with this causal effect by within-token rank correlation and
top-1 agreement.

Usage (one router per invocation):
  python eval_causal_removal.py --name smoke --router original --smoke
  python eval_causal_removal.py --name credmoe --router credmoe --checkpoint ... --tau 0.5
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
    free_model,
    load_router_model,
    row_spearman,
    spearman,
)


class Perturber:
    """Zeros the routing weight of one expert slot for selected (batch, position) rows."""

    def __init__(self, model, router):
        self.router = router
        self.state = {"layer": -1, "rows": None, "slot": -1}
        self.hooks = []
        self.zeroed = None
        if router != "credmoe":
            for idx, layer in enumerate(model.model.layers):
                mlp = getattr(layer, "mlp", None)
                if mlp is not None and hasattr(mlp, "gate"):
                    self.hooks.append(mlp.gate.register_forward_hook(self._make_hook(idx)))

    def _make_hook(self, idx):
        def hook_fn(module, args, output):
            if self.state["layer"] != idx or self.state["rows"] is None or self.state["slot"] < 0:
                return None
            logits, scores, indices = output
            w = scores.clone()
            w[self.state["rows"].to(w.device), self.state["slot"]] = 0.0
            return (logits, w, indices)

        return hook_fn

    def set(self, model, layer_idx, rows, slot):
        self.state = {"layer": layer_idx, "rows": rows, "slot": slot}
        if self.router == "credmoe":
            if self.zeroed is not None:
                self.zeroed._zero_slot = None
                self.zeroed = None
            if slot >= 0 and rows is not None:
                mlp = model.model.layers[layer_idx].mlp
                mlp._zero_slot = (rows, slot)
                self.zeroed = mlp

    def remove(self):
        for h in self.hooks:
            h.remove()


def next_token_nll(model, ids, positions=None):
    """Negative log-likelihood of the token at each position (teacher forced).

    ids: [T]. positions: optional [B] hidden positions q (1 <= q <= T-2). The value returned for q
    is the NLL of token q+1 computed from the hidden state at q, i.e. from the state that a
    perturbation of token q at any layer acts on. The LM head is evaluated only at the needed
    positions to keep memory small.

    Run with CREDMOE_DTYPE=float32. In bf16 a batched forward pass is not invariant to the
    batch composition: with B = 8 or 32 the unperturbed NLL differed from the single-position
    baseline by about 0.035 nats on average, and perturbing one element of a batch changed the
    NLL of the unperturbed elements by up to 0.13, which is larger than the effect of removing one
    expert. In float32 both differences are below 1e-4.
    """
    T = ids.shape[0]
    dev = ids.device
    if positions is None:
        hs = model.model(input_ids=ids.unsqueeze(0), attention_mask=torch.ones_like(ids).unsqueeze(0)).last_hidden_state[0]
        h, tgt = hs[:-1], ids[1:]
    else:
        B = len(positions)
        ids_b = ids.unsqueeze(0).expand(B, -1).contiguous()
        hs = model.model(input_ids=ids_b, attention_mask=torch.ones_like(ids_b)).last_hidden_state
        pos = torch.tensor(positions, device=dev)
        # hidden states may live on another GPU than the ids (device_map="auto")
        # the hidden state at position q is the one that receives the perturbation; it predicts token q+1
        h = hs[torch.arange(B, device=hs.device), pos.to(hs.device)]
        tgt = ids[pos + 1]
    logits = model.lm_head(h).float()
    lp = torch.log_softmax(logits, dim=-1)
    # the model may be split over several GPUs (device_map="auto"): the logits live on
    # the device of the LM head while the token ids stay on the first device
    return -lp.gather(1, tgt.unsqueeze(1).to(lp.device)).squeeze(1)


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
    p.add_argument("--skip", type=int, default=40000)
    p.add_argument("--n_seqs", type=int, default=4)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--n_positions", type=int, default=96)
    p.add_argument("--batch", type=int, default=1,
                   help="positions per perturbed forward pass; keep 1 (see next_token_nll)")
    p.add_argument("--layers", type=str, default="all", help="comma-separated MoE layer indices, or 'all'")
    p.add_argument("--flat_tolerance", type=float, default=1e-4,
                   help="a token-layer pair is left out of the correlations and agreements when the largest and "
                        "the smallest of its removal effects differ by at most this many nats")
    p.add_argument("--smoke", action="store_true", help="self-check on a tiny configuration; exits non-zero on failure")
    p.add_argument("--out_dir", type=str, default="/data/credmoe/outputs/audit/causal")
    args = p.parse_args()
    if args.smoke:
        args.layers = "0,12"
        args.n_positions, args.batch, args.n_seqs = 8, 1, 1

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    model, tok = load_router_model(
        args.router, args.model_name, args.checkpoint, args.hard_checkpoint,
        args.credential_dim, args.top_k, args.mode, args.tau,
    )
    dev = "cuda:0"
    layers = list(range(len(model.model.layers))) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    k = args.top_k
    coll = RouterCollector(model, args.router)
    perb = Perturber(model, args.router)

    lines = open(args.val_file, encoding="utf-8").read().splitlines()
    heldout = lines[args.skip : args.skip + args.n_seqs]

    QS = ("weight", "norm", "contrib")
    rho = {q: [] for q in QS}
    top1 = {q: 0 for q in QS}
    n_pairs = 0
    n_flat_delta = 0
    delta_at = {q: [] for q in ("weight", "norm", "contrib", "min_contrib", "random")}
    n_increase = 0
    n_removals = 0
    mean_abs_delta = []
    all_shape_off = []
    # per-pair arrays (loss change, weight and output norm of every selected expert, with the layer and
    # the position of the pair); saved next to the report and read by bootstrap_causal.py, which resamples
    # tokens to obtain confidence intervals for the quantities of the report
    pairs_dump = {key: [] for key in ("delta", "weight", "norm", "layer", "sequence", "position")}

    with torch.no_grad():
        for si, line in enumerate(heldout):
            enc = tok(line, truncation=True, max_length=args.max_length, return_tensors="pt").to(dev)
            ids = enc["input_ids"][0]
            T = ids.shape[0]
            # ---- baseline pass: losses and routing records --------------------------------
            coll.begin(True)
            base_nll = next_token_nll(model, ids).cpu()  # [T-1]; entry j = NLL of predicting token j+1
            coll.finish()
            if not torch.allclose(base_nll, next_token_nll(model, ids).cpu(), atol=1e-4):
                raise RuntimeError("baseline forward is not reproducible")
            rec = coll.records
            if any(rec[l]["norms"] is None for l in layers):
                raise RuntimeError("contributions were not collected")
            # stop recording during the perturbed passes (they would otherwise overwrite the records)
            coll.paused = True
            coll.records = {}
            for _idx, mlp in coll.moe_layers:
                if hasattr(mlp, "enable_expert_cache"):
                    mlp.enable_expert_cache(False)

            cand = list(range(1, T - 1))  # hidden position q is scored on token q+1
            positions = [cand[int((j + 0.5) * len(cand) / args.n_positions)] for j in range(min(args.n_positions, len(cand)))]
            n_batches = math.ceil(len(positions) / args.batch)
            pos_t = torch.tensor(positions)  # rows of the routing records for the probed positions
            print(f"  seq {si + 1}/{len(heldout)}: T={T}, {len(positions)} positions, {len(layers)} layers  ({time.time() - t0:.0f}s)", flush=True)

            # ---- same-shape null losses ------------------------------------------------------
            # The bf16 forward is not invariant to the batch shape: a batched pass without any
            # perturbation gives losses that differ from the single-sequence baseline by about as
            # much as the removal of one expert. Every perturbed pass is therefore compared with
            # a null pass of the same batch shape (repeated once to check that it is reproducible).
            null_nll = torch.zeros(len(positions))
            shape_off = []
            for b in range(n_batches):
                sl = slice(b * args.batch, (b + 1) * args.batch)
                pos = positions[sl]
                perb.set(model, layers[0], None, -1)
                nn0 = next_token_nll(model, ids, pos).cpu()
                nn1 = next_token_nll(model, ids, pos).cpu()
                if not torch.allclose(nn0, nn1, atol=1e-5):
                    raise RuntimeError("the same-shape null pass is not reproducible")
                null_nll[sl] = nn0
                shape_off.append((nn0 - base_nll[torch.tensor(pos)]).abs())
            all_shape_off.extend(shape_off)

            for lidx in layers:
                r = rec[lidx]
                w_k = r["w_k"].float()[pos_t.cpu()]  # [P, k] raw weights (slot order = score order)
                norms = r["norms"].float()[pos_t.cpu()]  # [P, k]
                contrib = w_k * norms
                delta = torch.zeros(len(positions), k)
                for slot in range(k):
                    for b in range(n_batches):
                        sl = slice(b * args.batch, (b + 1) * args.batch)
                        pos = positions[sl]
                        rows = torch.tensor([i * T + q for i, q in enumerate(pos)], device=dev)
                        perb.set(model, lidx, rows, slot)
                        pnll = next_token_nll(model, ids, pos).cpu()
                        delta[sl, slot] = pnll - null_nll[sl]
                        if args.smoke and slot == 0:
                            perb.set(model, lidx, None, -1)  # null perturbation, same batch shape
                            pnll0 = next_token_nll(model, ids, pos).cpu()
                            if not torch.allclose(pnll0, null_nll[sl], atol=1e-4):
                                raise RuntimeError("a null perturbation changed the loss of its batch")
                perb.set(model, lidx, None, -1)

                # a pair carries no ranking of the experts when all of its removals change the loss by the
                # same amount (within the tolerance of the reproducibility check above)
                var = (delta.max(dim=1) - delta.min(dim=1)) > args.flat_tolerance
                n_flat_delta += int((~var).sum())
                rs = {"weight": row_spearman(delta, w_k), "norm": row_spearman(delta, norms), "contrib": row_spearman(delta, contrib)}
                am = {"weight": w_k.argmax(1), "norm": norms.argmax(1), "contrib": contrib.argmax(1)}
                amax_d = delta.argmax(1)
                for q in QS:
                    rho[q].append(rs[q][var])
                    top1[q] += int((am[q][var] == amax_d[var]).sum())
                g = torch.arange(delta.shape[0])
                delta_at["weight"].append(delta[g, am["weight"]])
                delta_at["norm"].append(delta[g, am["norm"]])
                delta_at["contrib"].append(delta[g, am["contrib"]])
                delta_at["min_contrib"].append(delta[g, contrib.argmin(1)])
                delta_at["random"].append(delta.mean(1))
                n_pairs += int(var.sum())
                n_increase += int((delta > 0).sum())
                n_removals += delta.numel()
                mean_abs_delta.append(delta.abs().mean())
                pairs_dump["delta"].append(delta.float().cpu())
                pairs_dump["weight"].append(w_k.float().cpu())
                pairs_dump["norm"].append(norms.float().cpu())
                pairs_dump["layer"].append(torch.full((len(positions),), lidx))
                pairs_dump["sequence"].append(torch.full((len(positions),), si))
                pairs_dump["position"].append(torch.tensor(positions))
            coll.paused = False

    perb.remove()
    del coll, model
    free_model()

    def cat(q):
        return torch.cat(delta_at[q])

    np.savez_compressed(os.path.join(args.out_dir, f"{args.name}_causal_pairs.npz"),
                       **{key: torch.cat(value).numpy() for key, value in pairs_dump.items()})

    report = {
        "name": args.name, "router": args.router, "n_sequences": len(heldout),
        "layers": layers, "n_positions_per_sequence": args.n_positions, "batch": args.batch,
        "n_token_layer_pairs": n_pairs, "n_pairs_without_effect_variation": n_flat_delta,
        "n_removals": n_removals, "fraction_removals_increase_loss": round(n_increase / max(n_removals, 1), 4),
        "mean_abs_delta": round(float(torch.stack(mean_abs_delta).mean()), 4),
        "mean_abs_batch_shape_offset": round(float(torch.cat(all_shape_off).mean()), 4),
        "max_abs_batch_shape_offset": round(float(torch.cat(all_shape_off).max()), 4),
        "within_token_rho_vs_causal_effect": {q: round(float(torch.cat(rho[q]).mean()), 4) if len(rho[q]) else None for q in QS},
        "top1_agreement_with_causal_effect": {q: round(top1[q] / max(n_pairs, 1), 4) for q in QS},
        "top1_agreement_chance": round(1.0 / k, 4),
        "mean_loss_increase_when_removing": {
            "top_weight_expert": round(float(cat("weight").mean()), 4),
            "top_norm_expert": round(float(cat("norm").mean()), 4),
            "top_contrib_expert": round(float(cat("contrib").mean()), 4),
            "least_contrib_expert": round(float(cat("min_contrib").mean()), 4),
            "random_slot": round(float(cat("random").mean()), 4),
        },
        "runtime_s": round(time.time() - t0),
    }
    out = os.path.join(args.out_dir, f"{args.name}_causal.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    if args.smoke:
        assert n_removals > 0 and n_increase > 0, "no removal changed the loss"


if __name__ == "__main__":
    main()
