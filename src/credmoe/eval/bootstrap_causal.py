"""Confidence intervals for the expert-removal report, obtained by resampling tokens.

eval_causal_removal.py writes, next to its report, the arrays of every single removal
(<name>_causal_pairs.npz): for every token--layer pair the loss change caused by removing each of the
k selected experts, with the recorded weight and the expert output norm of that expert, and the layer,
the sequence and the position of the pair. The report averages these pairs, although they are not
independent: the pairs of the L layers of one token share that token. This script resamples tokens with
replacement and recomputes the quantities of the report on every resample; the 2.5 and 97.5 percentiles
of the resampled values are reported as a 95% confidence interval. Sequences are not resampled (there are
only a few), so the intervals do not account for variation between sequences.

Point estimates are computed from the same arrays and must reproduce the values of the report.

Usage:
  python bootstrap_causal.py --pairs <dir>/<name>_causal_pairs.npz --out <dir>/<name>_causal_boot.json
  optional: --n_boot 2000 --seed 0
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def row_spearman(a, b):
    """Spearman correlation row by row (the definition used by eval_causal_removal.py); a, b: [N, k]."""
    ra = a.argsort(axis=1).argsort(axis=1).astype(np.float64)
    rb = b.argsort(axis=1).argsort(axis=1).astype(np.float64)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(axis=1)) * np.sqrt((rb ** 2).sum(axis=1)) + 1e-12
    return (ra * rb).sum(axis=1) / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flat_tolerance", type=float, default=1e-4,
                    help="a pair is left out of the correlations and agreements when the largest and the "
                         "smallest of its removal effects differ by at most this many nats (same rule as "
                         "eval_causal_removal.py; 1e-4 is the tolerance of the reproducibility check there)")
    args = ap.parse_args()

    z = np.load(args.pairs)
    delta = z["delta"].astype(np.float64)  # [P, k]
    w = z["weight"].astype(np.float64)
    n = z["norm"].astype(np.float64)
    c = w * n
    layer, seq, pos = z["layer"].astype(np.int64), z["sequence"].astype(np.int64), z["position"].astype(np.int64)
    P, k = delta.shape
    layer_ids = np.unique(layer)  # the MoE layer indices probed; 'all' gives 0, ..., L-1, the self-check a subset
    n_layers = len(layer_ids)

    # one row per token: the pairs of a token are those of its L layers. eval_causal_removal.py stores the
    # pairs sequence by sequence and layer by layer, so they are sorted by sequence, position and layer here.
    order = np.lexsort((layer, pos, seq))
    delta, w, n, c = delta[order], w[order], n[order], c[order]
    layer, seq, pos = layer[order], seq[order], pos[order]
    assert P % n_layers == 0 and np.array_equal(layer.reshape(-1, n_layers), np.tile(layer_ids, (P // n_layers, 1))), \
        "every token must have one pair per layer"
    n_tokens = P // n_layers
    n_seq = len(np.unique(seq))

    # a pair carries no ranking of the experts when all of its removals change the loss by the same amount
    # (within the tolerance); the difference between the largest and the smallest effect is used instead of
    # a variance because it does not depend on the floating-point precision of the computation
    valid = (delta.max(axis=1) - delta.min(axis=1)) > args.flat_tolerance
    amax = delta.argmax(axis=1)
    am = {"weight": w.argmax(axis=1), "norm": n.argmax(axis=1), "contrib": c.argmax(axis=1)}
    avg = delta.mean(axis=1)

    per_pair = {}
    for q, x in (("weight", w), ("norm", n), ("contrib", c)):
        per_pair["rho_" + q] = row_spearman(delta, x)
        per_pair["hit_" + q] = (am[q] == amax).astype(np.float64)
    for q, x in (("weight", w), ("contrib", c)):
        per_pair["rho_abs_" + q] = row_spearman(np.abs(delta), x)
    per_pair["d_top_weight"] = delta[np.arange(P), am["weight"]] - avg
    per_pair["d_top_contrib"] = delta[np.arange(P), am["contrib"]] - avg
    per_pair["d_least_contrib"] = delta[np.arange(P), c.argmin(axis=1)] - avg
    per_pair["m_top_contrib"] = delta[np.arange(P), am["contrib"]]
    per_pair["m_least_contrib"] = delta[np.arange(P), c.argmin(axis=1)]
    per_pair["m_avg"] = avg
    per_pair["abs_delta"] = np.abs(delta).mean(axis=1)
    per_pair["increase"] = (delta > 0).mean(axis=1)

    # quantities averaged over the pairs with varying removal effects (correlations and agreements) ...
    ranked = ("rho_weight", "rho_norm", "rho_contrib", "rho_abs_weight", "rho_abs_contrib",
              "hit_weight", "hit_norm", "hit_contrib")
    # ... and over all pairs (loss changes)
    plain = ("d_top_weight", "d_top_contrib", "d_least_contrib", "m_top_contrib", "m_least_contrib",
              "m_avg", "abs_delta", "increase")

    def sums(q):
        # the correlations and agreements of pairs without a ranking (valid is False) do not count
        values = per_pair[q] * valid if q in ranked else per_pair[q]
        return values.reshape(n_tokens, n_layers).sum(axis=1)

    tok_num = {q: sums(q) for q in ranked + plain}
    tok_den = {q: valid.reshape(n_tokens, n_layers).sum(axis=1) for q in ranked}
    tok_den.update({q: np.full(n_tokens, float(n_layers)) for q in plain})

    def stats(num, den):
        return {q: float(num[q] / den[q]) for q in num}

    point = stats({q: tok_num[q].sum() for q in tok_num}, {q: tok_den[q].sum() for q in tok_den})

    rng = np.random.default_rng(args.seed)
    counts = rng.multinomial(n_tokens, np.full(n_tokens, 1.0 / n_tokens), size=args.n_boot)  # [B, n_tokens]
    boot = {q: (counts @ tok_num[q]) / (counts @ tok_den[q]) for q in tok_num}
    ci_lo = {q: float(np.percentile(v, 2.5)) for q, v in boot.items()}
    ci_hi = {q: float(np.percentile(v, 97.5)) for q, v in boot.items()}

    # descriptive: means by layer
    per_layer = {}
    for q in ("d_top_contrib", "m_avg", "abs_delta", "hit_contrib"):
        per_layer[q] = [round(float(v), 5) for v in
                        np.array([per_pair[q][layer == l][valid[layer == l]].mean() for l in layer_ids])]

    report = {
        "name": args.pairs.replace("\\", "/").split("/")[-1].replace("_causal_pairs.npz", ""),
        "n_tokens": int(n_tokens), "n_sequences": int(n_seq), "n_pairs": int(P),
        "n_pairs_without_effect_variation": int((~valid).sum()),
        "n_boot": args.n_boot, "seed": args.seed,
        "flat_rule": "pairs whose largest and smallest removal effect differ by at most the tolerance (nats) "
                     "are left out of the correlations and agreements",
        "flat_tolerance": args.flat_tolerance,
        "resampling": "tokens with replacement; all layers of a token stay together; sequences not resampled",
        "point": {q: round(v, 5) for q, v in point.items()},
        "ci_lo": {q: round(ci_lo[q], 5) for q in point},
        "ci_hi": {q: round(ci_hi[q], 5) for q in point},
        "per_layer_mean": per_layer,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report[k] for k in ("name", "n_tokens", "n_pairs", "n_boot")}))
    for q in point:
        print(f"  {q:16s} {point[q]:+.4f}  [{ci_lo[q]:+.4f}, {ci_hi[q]:+.4f}]")


if __name__ == "__main__":
    main()
