"""软路由：凭证与专家身份向量软匹配，输出多路分配权重。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .entmax import entmax15, sparsemax, soft_topk


class SoftRouter(nn.Module):
    """凭证化软路由。

    每个专家 e_j 持有一个可学习"身份向量" k_j；
    凭证 c_i 与 k_j 做温度缩放余弦相似度，经稀疏化归一化得到分配权重 a_ij。
    """

    def __init__(
        self,
        credential_dim: int,
        num_experts: int,
        top_k: int = 8,
        mode: str = "soft_topk",
        tau: float = 0.1,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.mode = mode
        self.tau = tau

        # 专家身份向量
        self.expert_keys = nn.Parameter(torch.empty(num_experts, credential_dim))
        nn.init.normal_(self.expert_keys, std=0.02)

    def compute_logits(self, credentials: torch.Tensor) -> torch.Tensor:
        c = F.normalize(credentials, dim=-1)
        k = F.normalize(self.expert_keys, dim=-1)
        return torch.matmul(c, k.transpose(0, 1)) / self.tau

    def forward(self, credentials: torch.Tensor):
        """credentials: [*, credential_dim] -> (weights [*, num_experts], logits)"""
        logits = self.compute_logits(credentials)
        if self.mode == "soft_topk":
            weights = soft_topk(logits, self.top_k)
        elif self.mode == "entmax":
            weights = entmax15(logits)
        elif self.mode == "sparsemax":
            weights = sparsemax(logits)
        else:
            raise ValueError(f"Unknown routing mode: {self.mode}")
        return weights, logits
