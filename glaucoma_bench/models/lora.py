"""Minimal LoRA implementation (Paper 1, Eq. 1-2).

A frozen pretrained weight matrix W receives a trainable low-rank update
dW = B @ A (A: in->r, B: r->out), scaled by alpha / r.  LoRA is injected into
the linear projection layers of the ViT backbone (qkv, proj, fc1, fc2 —
the attention and MLP projections, matching Paper 1's "all linear layers"
policy for transformer blocks), while the classification head stays trainable.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn

DEFAULT_TARGETS = ("qkv", "proj", "fc1", "fc2")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.base(x)
        lora = (self.dropout(x) @ self.lora_A.transpose(0, 1))
        lora = lora @ self.lora_B.transpose(0, 1) * self.scaling
        return out + lora


def inject_lora(model: nn.Module, r: int = 8, alpha: float | None = None,
                dropout: float = 0.1,
                targets=DEFAULT_TARGETS) -> tuple[nn.Module, int]:
    """Replace matching nn.Linear modules with LoRALinear wrappers.

    Returns (model, n_injected).  alpha defaults to 2*r (Paper 1 kept the
    scaling factor fixed at 2x the rank).
    """
    alpha = alpha if alpha is not None else 2 * r
    replacements = []
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if not isinstance(child, nn.Linear):
                continue
            if any(t in child_name for t in targets) and "head" not in child_name:
                replacements.append((name, child_name, child))
    for parent_name, child_name, child in replacements:
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, LoRALinear(child, r, alpha, dropout))
    return model, len(replacements)
