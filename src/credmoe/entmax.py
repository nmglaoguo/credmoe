"""稀疏化归一化算子：sparsemax / entmax15 / soft_topk。

软多路分配需要把相似度 logits 转成稀疏概率分布，
避免"每个 token 激活所有专家"导致计算量爆炸。

- sparsemax (Martins & Astudillo 2016)：完全稀疏，闭式解。
- entmax15 (Peters et al. 2019, alpha=1.5)：软稀疏，更平滑。
- soft_topk：固定 k 个专家 + softmax 归一，工程最友好（v1 推荐）。
"""
from __future__ import annotations

import torch


def sparsemax(logits: torch.Tensor) -> torch.Tensor:
    """Sparsemax，输出稀疏概率分布（仅支持最后一维）。"""
    z = logits
    z_sorted, _ = torch.sort(z, dim=-1, descending=True)
    z_cumsum = torch.cumsum(z_sorted, dim=-1) - 1.0
    k = torch.arange(1, z.shape[-1] + 1, device=z.device, dtype=z.dtype)

    # 支撑集大小：满足 z_sorted - (cumsum/k) > 0 的项数
    cond = z_sorted - z_cumsum / k > 0
    rho = cond.sum(dim=-1, keepdim=True)
    rho = torch.clamp(rho, min=1)
    tau = z_cumsum.gather(-1, rho.long() - 1) / rho
    return torch.clamp(z - tau, min=0.0)


def entmax15(logits: torch.Tensor, n_iter: int = 60) -> torch.Tensor:
    """Entmax15（alpha=1.5）：p_i = ((z_i - tau)/2)_+^2，二分法求 tau 使 sum=1。"""
    z = logits - logits.max(dim=-1, keepdim=True).values  # 数值稳定，不影响结果
    zmax = z.max(dim=-1, keepdim=True).values
    lo = zmax - 2.0
    hi = zmax

    for _ in range(n_iter):
        mid = (lo + hi) / 2
        p = torch.clamp((z - mid) / 2.0, min=0.0) ** 2
        s = p.sum(dim=-1, keepdim=True)
        # s > 1 说明 tau 太小，需增大 -> lo = mid
        lo = torch.where(s > 1.0, mid, lo)
        hi = torch.where(s > 1.0, hi, mid)

    tau = (lo + hi) / 2
    return torch.clamp((z - tau) / 2.0, min=0.0) ** 2


def soft_topk(logits: torch.Tensor, k: int) -> torch.Tensor:
    """软 top-k：保留 logits 最大的 k 项做 softmax 归一，其余置 0。

    每 token 固定 k 个专家，batch 化简单，v1 主实现。
    """
    topk_logits, topk_idx = logits.topk(k, dim=-1)
    weights = torch.zeros_like(logits)
    weights.scatter_(-1, topk_idx, torch.softmax(topk_logits, dim=-1))
    return weights
