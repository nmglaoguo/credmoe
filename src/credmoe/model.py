"""模型装配：把 Qwen MoE 模型的路由层就地替换为 CredMoE。"""
from __future__ import annotations

import torch.nn as nn

from .moe_layer import CredMoEBlock


def _is_moe_block(module: nn.Module) -> bool:
    cls = type(module).__name__
    return cls in ("Qwen2MoeSparseMoeBlock", "Qwen3MoeSparseMoeBlock", "MixtralSparseMoeBlock")


def convert_to_credmoe(
    model,
    credential_dim: int = 64,
    top_k: int = 8,
    mode: str = "soft_topk",
    tau: float = 0.1,
    freeze_experts: bool = True,
):
    """就地替换 MoE block，并（默认）冻结专家、仅训练凭证编码器 + 路由。

    model: 已加载的 Qwen MoE 模型（AutoModelForCausalLM）
    """
    config = model.config
    config.credential_dim = credential_dim  # 写入 config，便于保存/加载

    layers = getattr(model, "model", model).layers
    n_converted = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and _is_moe_block(mlp):
            layer.mlp = CredMoEBlock(config, mlp, credential_dim, top_k, mode, tau)
            n_converted += 1

    print(f"[CredMoE] 已替换 {n_converted} 个 MoE 层。")

    if freeze_experts:
        # 全部冻结，再解冻凭证编码器 + 路由参数
        for p in model.parameters():
            p.requires_grad = False
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and hasattr(mlp, "credential_encoder"):
                for p in mlp.credential_encoder.parameters():
                    p.requires_grad = True
                for p in mlp.router.parameters():
                    p.requires_grad = True
        print("[CredMoE] 已冻结专家权重，仅训练凭证编码器 + 路由。")

    return model


def collect_credmoe_params(model) -> dict:
    """收集新增可训练参数（凭证编码器 + 路由），返回 name -> Parameter。"""
    out = {}
    for name, p in model.named_parameters():
        if "credential_encoder" in name or "router" in name:
            out[name] = p
    return out


def save_credmoe_weights(model, path: str) -> None:
    """只保存凭证编码器 + 路由权重（专家权重沿用原始模型，无需重复保存）。"""
    import torch

    state = {k: v.data.cpu().clone() for k, v in collect_credmoe_params(model).items()}
    torch.save(state, path)
    print(f"[CredMoE] 已保存 {len(state)} 个可训练参数到 {path}")


def load_credmoe_weights(model, path: str) -> None:
    """把保存的凭证编码器 + 路由权重加载回已 convert 的模型。"""
    import torch

    params = torch.load(path, map_location="cpu")
    state = model.state_dict()
    loaded = 0
    for k, v in params.items():
        if k in state:
            state[k].copy_(v.to(state[k].dtype))
            loaded += 1
    model.load_state_dict(state)
    print(f"[CredMoE] 已加载 {loaded}/{len(params)} 个参数")
