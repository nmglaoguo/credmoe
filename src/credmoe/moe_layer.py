"""CredMoE 层：把 Qwen MoE block 的 top-k 硬路由替换为凭证化软路由。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .credential import CredentialEncoder
from .entmax import entmax15, sparsemax
from .routing import SoftRouter


class CredMoEBlock(nn.Module):
    """复用原模型 experts / shared_expert 权重，仅替换路由逻辑为凭证化软路由。

    兼容 Qwen2MoeExperts（合并矩阵 + group GEMM）接口：
        experts(hidden_states, top_k_index, top_k_weights) -> [N, D]
    """

    def __init__(
        self,
        config,
        original_block: nn.Module,
        credential_dim: int = 64,
        top_k: int = 8,
        mode: str = "soft_topk",
        tau: float = 0.1,
    ):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_size = config.hidden_size
        self.top_k = top_k
        self.mode = mode

        # 复用原专家（合并矩阵）+ 共享专家（Qwen1.5-MoE 有，Mixtral 没有）
        self.experts = original_block.experts
        self.shared_expert = getattr(original_block, "shared_expert", None)
        self.shared_expert_gate = getattr(original_block, "shared_expert_gate", None)
        self.has_shared_expert = self.shared_expert is not None

        # 新增：凭证编码器 + 软路由
        self.credential_encoder = CredentialEncoder(self.hidden_size, credential_dim)
        self.router = SoftRouter(credential_dim, self.num_experts, top_k=top_k, mode=mode, tau=tau)

        self._provenance = None  # 缓存本层分配权重，供审计溯源
        self._cache_experts = False  # 是否缓存逐专家输出（faithfulness 评测）
        self._cached_expert_outs = None  # list of [N, D]，对应 top-k 位置
        self._cached_expert_weights = None  # [N, k]
        self._cached_expert_indices = None  # [N, k]，审计评测用（定位每个位置的专家 id）

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, T, D = hidden_states.shape
        flat = hidden_states.reshape(-1, D)  # [N, D]

        # 设备/dtype 对齐（兼容 device_map 的 accelerate hooks）
        dev = flat.device
        dt = flat.dtype
        if (
            next(self.credential_encoder.parameters()).device != dev
            or next(self.credential_encoder.parameters()).dtype != dt
        ):
            self.credential_encoder = self.credential_encoder.to(device=dev, dtype=dt)
            self.router = self.router.to(device=dev, dtype=dt)

        # 1) 凭证 + 软匹配 -> 相似度 logits [N, E]
        cred = self.credential_encoder(flat)
        self._credential_raw = cred  # 可微凭证（监督训练用，供分类损失反传）
        logits = self.router.compute_logits(cred)

        # 2) 软多路分配权重：得到 top_k_index [N, k] 与 top_k_weights [N, k]
        if self.mode == "soft_topk":
            topk_values, topk_indices = logits.topk(self.top_k, dim=-1)
            topk_weights = torch.softmax(topk_values, dim=-1).to(dtype=logits.dtype)
        elif self.mode == "entmax":
            weights = entmax15(logits)
            topk_weights, topk_indices = weights.topk(self.top_k, dim=-1)
        elif self.mode == "sparsemax":
            weights = sparsemax(logits)
            topk_weights, topk_indices = weights.topk(self.top_k, dim=-1)
        else:
            raise ValueError(f"Unknown routing mode: {self.mode}")

        # 记录审计证据（稀疏分配矩阵 [N, E]）
        topk_weights = topk_weights.to(dtype=logits.dtype)
        # 因果移除实验用：把指定 (token 行, 槽位) 上的专家权重置零（不重新归一化）
        if getattr(self, "_zero_slot", None) is not None:
            rows, slot = self._zero_slot
            topk_weights = topk_weights.clone()
            topk_weights[rows.to(topk_weights.device), slot] = 0.0
        provenance = torch.zeros_like(logits)
        provenance.scatter_(1, topk_indices, topk_weights)
        self._provenance = provenance.detach()  # 审计用（无梯度）
        self._provenance_raw = provenance  # 监督训练用（可微，供分类损失反传）

        # 3) 软多路分配（复用 Qwen2MoeExperts 的 group GEMM）
        expert_output = self.experts(flat, topk_indices, topk_weights)  # [N, D]

        # 3.5) 可选：缓存逐专家输出（faithfulness 评测）
        if self._cache_experts:
            # 逐专家重算输出范数（按专家遍历，专家权重不复制；同一专家的 token 分批处理以限制激活显存）
            Ntok = flat.shape[0]
            norms_k = torch.zeros(Ntok, self.top_k, dtype=torch.float32, device=flat.device)
            E = self.experts.gate_up_proj.shape[0]
            for e in range(E):
                pos, slot = (topk_indices == e).nonzero(as_tuple=True)
                m = pos.numel()
                if m == 0:
                    continue
                x = flat[pos]
                for s in range(0, m, 256):
                    gu = F.linear(x[s:s + 256], self.experts.gate_up_proj[e])
                    gate, up = gu.chunk(2, dim=-1)
                    act = self.experts.act_fn(gate) * up
                    out = F.linear(act, self.experts.down_proj[e])
                    norms_k[pos[s:s + 256], slot[s:s + 256]] = out.float().norm(dim=-1)
            self._cached_expert_outs = norms_k  # per-slot output norms (sufficient for faithfulness)
            self._cached_expert_weights = topk_weights.detach()
            self._cached_expert_indices = topk_indices.detach()

        # 4) 共享专家（仅骨干模型有时存在）
        output = expert_output
        if self.has_shared_expert:
            shared = self.shared_expert(flat)
            shared = torch.sigmoid(self.shared_expert_gate(flat)) * shared
            output = output + shared

        return output.reshape(B, T, D)

    def get_provenance(self) -> torch.Tensor:
        """返回本层审计证据（分配权重矩阵），供溯源分析。"""
        return self._provenance

    def get_provenance_raw(self) -> torch.Tensor:
        """返回本层可微的分配权重矩阵（未 detach），供监督训练的分类损失反传。"""
        return self._provenance_raw

    def get_credential_raw(self) -> torch.Tensor:
        """返回本层可微的凭证向量（未 detach），供监督训练的分类损失反传。"""
        return self._credential_raw

    def enable_expert_cache(self, flag: bool = True):
        """开启/关闭逐专家输出缓存（faithfulness 评测用）。"""
        self._cache_experts = flag
        if not flag:
            self._cached_expert_outs = None
            self._cached_expert_weights = None
            self._cached_expert_indices = None

    def get_expert_cache(self):
        """返回 (expert_outs, weights)：expert_outs 是 list of [N,D]，weights 是 [N,k]。"""
        return self._cached_expert_outs, self._cached_expert_weights
