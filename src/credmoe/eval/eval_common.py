"""Shared helpers for the unified route-audit evaluation.

All routers (original pre-trained top-k gate, re-initialised trained top-k gate,
CredMoE) are evaluated on exactly the same tokens with exactly the same metric
code, so that auditability numbers are directly comparable across routers.
"""
from __future__ import annotations

import gc

import numpy as np
import torch
import torch.nn.functional as F

MODEL_PATH = "/data/models/Qwen1.5-MoE-A2.7B"


def make_max_memory():
    """Per-GPU memory cap passed to device_map='auto'.

    The default 17 GiB leaves headroom on 24 GB cards; set CREDMOE_MAX_MEM
    (e.g. 27GiB) on cards with more memory.
    """
    import os

    n = torch.cuda.device_count()
    cap = os.environ.get("CREDMOE_MAX_MEM", "17GiB")
    mm = {i: cap for i in range(n)}
    mm["cpu"] = os.environ.get("CREDMOE_MAX_MEM_CPU", "80GiB")
    return mm


def expert_chunk(experts, target_bytes=1.5e9):
    """Number of tokens whose per-expert weights are gathered at once when the
    selected experts are re-evaluated individually (keeps peak memory ~1.5 GB)."""
    inter = experts.down_proj.shape[-1]
    hidden = experts.down_proj.shape[1]
    per_token = 2 * (2 * inter * hidden + hidden * inter)  # gate_up + down, bf16
    return max(1, min(64, int(target_bytes // per_token)))


def free_model(_unused=None):
    gc.collect()
    torch.cuda.empty_cache()


def load_router_model(
    router: str,
    model_name: str = MODEL_PATH,
    checkpoint: str | None = None,
    hard_checkpoint: str | None = None,
    credential_dim: int = 64,
    top_k: int = 4,
    mode: str = "soft_topk",
    tau: float = 0.5,
):
    """router: 'original' | 'hard_topk' | 'credmoe'."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = ensure_pad_token(AutoTokenizer.from_pretrained(model_name, trust_remote_code=True))
    # CREDMOE_DTYPE=float32 gives a numerically clean forward pass (needed for the causal-removal
    # measurement, where a batched bf16 pass is not invariant to the batch composition)
    import os

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
        os.environ.get("CREDMOE_DTYPE", "bfloat16")
    ]
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="auto",
        max_memory=make_max_memory(),
    )
    if router == "credmoe":
        from credmoe import convert_to_credmoe, load_credmoe_weights

        model = convert_to_credmoe(model, credential_dim, top_k, mode, tau, freeze_experts=True)
        if not checkpoint:
            raise ValueError("credmoe router needs --checkpoint")
        load_credmoe_weights(model, checkpoint)
    elif router == "hard_topk":
        if not hard_checkpoint:
            raise ValueError("hard_topk router needs --hard_checkpoint")
        gate_state = torch.load(hard_checkpoint, map_location="cpu")
        missing, unexpected = model.load_state_dict(gate_state, strict=False)
        if len(unexpected) != 0:
            raise RuntimeError(f"unexpected keys in gate checkpoint: {unexpected[:3]}")
        n_gate = sum(1 for k in model.state_dict() if ".mlp.gate." in k)
        print(f"[loader] hard top-k gate weights loaded: {len(gate_state)} tensors "
              f"(model has {n_gate} gate tensors)")
    elif router != "original":
        raise ValueError(f"unknown router {router}")
    model.eval()
    return model, tok


def ensure_pad_token(tok):
    """Mixtral's tokenizer has no pad token; batching needs one (the collator masks pads in the labels)."""
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def recompute_expert_norms(experts, flat, indices, chunk=256):
    """Per-expert output norms ||E_j(h_i)|| for the selected experts.

    flat: [N, D] layer input; indices: [N, k] selected expert ids.
    Returns float32 [N, k]. Loops over experts so that each expert's weights are
    used where they live (no per-token copies); tokens of one expert are processed
    in batches of `chunk` to bound the activation memory.
    """
    import torch.nn.functional as F

    N = flat.shape[0]
    k = indices.shape[1]
    norms = torch.zeros(N, k, dtype=torch.float32, device=flat.device)
    for e in range(experts.gate_up_proj.shape[0]):
        pos, slot = (indices == e).nonzero(as_tuple=True)
        m = pos.numel()
        if m == 0:
            continue
        x = flat[pos]
        for s in range(0, m, chunk):
            gu = F.linear(x[s : s + chunk], experts.gate_up_proj[e])
            gate, up = gu.chunk(2, dim=-1)
            act = experts.act_fn(gate) * up
            out = F.linear(act, experts.down_proj[e])
            norms[pos[s : s + chunk], slot[s : s + chunk]] = out.float().norm(dim=-1)
    return norms


def row_spearman(a, b):
    """Spearman correlation row-by-row. a, b: [N, k]."""
    ra = a.argsort(dim=1).argsort(dim=1).float()
    rb = b.argsort(dim=1).argsort(dim=1).float()
    ra = ra - ra.mean(dim=1, keepdim=True)
    rb = rb - rb.mean(dim=1, keepdim=True)
    den = ra.norm(dim=1) * rb.norm(dim=1) + 1e-12
    return (ra * rb).sum(dim=1) / den


def spearman(x, y):
    """Pooled Spearman correlation between two 1-D tensors."""
    rx = x.argsort().argsort().float()
    ry = y.argsort().argsort().float()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = rx.norm() * ry.norm()
    if den < 1e-12:
        return 0.0
    return float((rx * ry).sum() / den)


class RouterCollector:
    """Collects per-layer routing records (weights, and optionally exact contributions)
    for every forward pass of a model, for any router type."""

    def __init__(self, model, router: str):
        self.model = model
        self.router = router
        self.need_contrib = False
        self.paused = False  # when True, hooks record nothing (used by the causal-removal evaluation)
        self.records = {}  # layer idx -> dict(weights [N,E], contrib [N,E] | None)
        self.hooks = []
        layers = getattr(model, "model", model).layers
        self.moe_layers = []
        for idx, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            if mlp is None:
                continue
            if hasattr(mlp, "get_provenance"):
                self.moe_layers.append((idx, mlp))
            elif hasattr(mlp, "gate"):
                self.hooks.append(mlp.gate.register_forward_hook(self._make_hook(idx, mlp)))
                self.moe_layers.append((idx, mlp))

    def _make_hook(self, idx, mlp):
        def hook_fn(module, args, output):
            if self.paused:
                return None
            scores = output[1].detach()  # [N, k]
            indices = output[2].detach()  # [N, k]
            E = output[0].shape[-1]
            N = scores.shape[0]
            w = torch.zeros(N, E, dtype=torch.float32, device=scores.device)
            w.scatter_(1, indices, scores.float())
            contrib = None
            norms = None
            if self.need_contrib:
                flat = args[0].detach()
                if flat.dim() == 3:
                    flat = flat.reshape(-1, flat.shape[-1])
                norms = recompute_expert_norms(mlp.experts, flat, indices)
                c = torch.zeros_like(w)
                c.scatter_(1, indices, norms * scores.float())
                contrib = c
            self.records[idx] = {"weights": w.cpu(), "contrib": contrib.cpu() if contrib is not None else None,
                                 "idx": indices.cpu(), "w_k": scores.float().cpu(),
                                 "norms": norms.cpu() if norms is not None else None}

        return hook_fn

    def begin(self, need_contrib: bool):
        self.need_contrib = need_contrib
        self.records = {}
        if self.router == "credmoe":
            for _idx, mlp in self.moe_layers:
                mlp.enable_expert_cache(need_contrib)

    def finish(self):
        """Called after the forward pass; for CredMoE the records are read from the block cache."""
        if self.router != "credmoe":
            return
        for idx, mlp in self.moe_layers:
            p = mlp.get_provenance()
            if p is None:
                continue
            w = p.float().cpu()
            contrib, norms = None, None
            outs, weights = mlp.get_expert_cache()
            indices = getattr(mlp, "_cached_expert_indices", None)
            if self.need_contrib and outs is not None and indices is not None:
                norms = outs.float().cpu()  # [N, k] per-slot output norms (see CredMoEBlock.forward)
                c = torch.zeros_like(w)
                c.scatter_(1, indices.cpu(), norms * weights.float().cpu())
                contrib = c
            self.records[idx] = {"weights": w, "contrib": contrib,
                                 "idx": indices.cpu() if indices is not None else None,
                                 "w_k": weights.float().cpu() if weights is not None else None,
                                 "norms": norms}

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []


def layer_audit_stats(w: torch.Tensor, top_k: int):
    """Routing statistics of one layer's dense weight matrix w [N, E].

    The backbone's own gate (norm_topk_prob = False) assigns *unnormalised*
    partial-softmax weights whose row sum (the captured softmax mass) is below 1,
    whereas CredMoE renormalises the selected weights to sum to 1. Readability
    statistics are therefore computed on the row-normalised weights, and the
    captured mass is reported separately.
    """
    nz = (w > 1e-8).float()
    active = nz.sum(dim=-1)  # [N]
    mass = w.sum(dim=-1, keepdim=True)  # [N, 1]
    u = w / (mass + 1e-20)
    entropy = -(u * (u + 1e-12).log()).sum(dim=-1)
    top1 = u.max(dim=-1).values
    return {
        "tokens": int(w.shape[0]),
        "completeness": float((active == top_k).float().mean()),
        "sparsity": float(1.0 - nz.mean()),
        "mean_active_experts": float(active.mean()),
        "mean_top1_weight_ratio": float(top1.mean()),
        "mean_entropy": float(entropy.mean()),
        "mean_entropy_normalised": float((entropy / (active.float() + 1e-12).log()).mean()),
        "mean_captured_mass": float(mass.mean()),
    }


def faithfulness_stats(w: torch.Tensor, c: torch.Tensor, top_k: int):
    """Agreement between routing weights and exact contributions on one layer.

    w, c: [N, E] dense weights and contributions a_ij * ||E_j(h_i)||.
    Only the top-k non-zero entries of each row are considered.
    """
    k = min(top_k, w.shape[1])
    wa, idx = w.topk(k, dim=-1)  # [N, k]
    ca = c.gather(1, idx)
    ua = wa / (wa.sum(dim=-1, keepdim=True) + 1e-20)  # weights renormalised over the selected experts
    share = ca / (ca.sum(dim=-1, keepdim=True) + 1e-20)
    within = row_spearman(wa, ca)
    return {
        "spearman_pooled": round(spearman(wa.reshape(-1), ca.reshape(-1)), 4),
        "spearman_within_token": round(float(within.mean()), 4),
        "top1_agreement": round(float((wa.argmax(-1) == ca.argmax(-1)).float().mean()), 4),
        "mean_total_variation_gap": round(float(0.5 * (ua - share).abs().sum(-1).mean()), 4),
        "median_top_weight_share": round(float(ua.max(-1).values.median()), 4),
        "median_top_contrib_share": round(float(share.max(-1).values.median()), 4),
    }


def compute_auc(y_true, scores) -> float:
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
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bootstrap_auc_ci(y_true, scores, n_boot=2000, seed=0):
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    aucs = []
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    for _ in range(n_boot):
        p = rng.choice(pos_idx, len(pos_idx), replace=True)
        n = rng.choice(neg_idx, len(neg_idx), replace=True)
        aucs.append(compute_auc(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[scores[p], scores[n]]))
    aucs = np.array(aucs)
    return [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]


def fit_logreg(X, y, l2=1e-2):
    """L2-regularised logistic regression (LBFGS). X is standardised inside."""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    X = np.nan_to_num(X)
    mu = X.mean(0, keepdims=True)
    sd = X.std(0, keepdims=True) + 1e-8
    Xn = (X - mu) / sd
    Xt = torch.tensor(Xn)
    yt = torch.tensor(y)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=500)

    def closure():
        opt.zero_grad()
        logits = Xt @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, yt) + l2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)

    def predict(Z):
        Zn = (np.asarray(Z, dtype=np.float32) - mu) / sd
        with torch.no_grad():
            return (torch.tensor(Zn) @ w + b).numpy()

    return predict
