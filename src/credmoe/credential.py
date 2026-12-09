"""凭证编码器：从 token 隐藏状态生成可学习凭证向量。"""
from __future__ import annotations

import torch
import torch.nn as nn


class CredentialEncoder(nn.Module):
    """把 token 隐藏状态 h_i 投影为凭证 c_i = norm(W_c · h_i)。

    凭证编码 token 的语义签名与来源信息；分配历史经跨层证据链体现。
    """

    def __init__(self, hidden_size: int, credential_dim: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, credential_dim, bias=False)
        self.norm = nn.LayerNorm(credential_dim, eps=1e-5)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """hidden_states: [*, hidden_size] -> credentials: [*, credential_dim]"""
        return self.norm(self.proj(hidden_states))
