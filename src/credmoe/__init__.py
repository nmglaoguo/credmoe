"""CredMoE：凭证化软路由（Credential-based Soft Routing for MoE）。

一个 token 携带可学习"凭证"向量，与专家身份向量软匹配，
实现一对多的软多路分配，并在前向过程天然产出可审计证据链。
"""
from .entmax import sparsemax, entmax15, soft_topk
from .credential import CredentialEncoder
from .routing import SoftRouter
from .moe_layer import CredMoEBlock
from .model import (
    convert_to_credmoe,
    collect_credmoe_params,
    save_credmoe_weights,
    load_credmoe_weights,
)

__all__ = [
    "sparsemax",
    "entmax15",
    "soft_topk",
    "CredentialEncoder",
    "SoftRouter",
    "CredMoEBlock",
    "convert_to_credmoe",
    "collect_credmoe_params",
    "save_credmoe_weights",
    "load_credmoe_weights",
]
