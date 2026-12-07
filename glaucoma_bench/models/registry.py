"""Model registry: ViT+LoRA (Paper-1 recipe), transfer CNNs (Paper 3), and
the hybrid deep-handcrafted family (Paper 2 Framework 1)."""
from __future__ import annotations

import os

import torch
import torch.nn as nn

import timm

from .lora import inject_lora

VIT_ARCH = "vit_base_patch16_224"

# Paper 3 architectures (timm names; each entry tries aliases in order).
CNN_ARCHS = {
    "vgg16": ["vgg16"],
    "vgg19": ["vgg19"],
    "resnet50": ["resnet50"],
    "inception_v3": ["inception_v3", "tf_inception_v3"],
    "xception": ["xception", "legacy_xception", "xception41"],
    "densenet121": ["densenet121"],
    "efficientnet_b0": ["efficientnet_b0"],
    "efficientnet_b4": ["efficientnet_b4"],
    "swin_t": ["swin_tiny_patch4_window7_224"],
}

FEATURE_DIMS = {
    "densenet121": 1024,
    "efficientnet_b0": 1280,
    "efficientnet_b4": 1792,
    "swin_tiny_patch4_window7_224": 768,
    "vit_large_patch16_224": 1024,
}

DL_MODELS = ["vit_lora", "retfound"] + list(CNN_ARCHS.keys())
# Hybrid ablation variants (feature sources -> mRMR -> Random Forest)
HYBRID_MODELS = ["hybrid_vit", "hybrid_resnet50", "hybrid_cnn_vit",
                 "hybrid_cnn_vit_handcrafted"]

ALL_MODELS = DL_MODELS + HYBRID_MODELS


def _create_timm(aliases: list[str], pretrained: bool, num_classes: int):
    last_err = None
    for arch in aliases:
        try:
            return timm.create_model(arch, pretrained=pretrained,
                                     num_classes=num_classes), arch
        except Exception as e:  # name not present in this timm version
            last_err = e
    raise RuntimeError(f"No timm architecture among {aliases}: {last_err}")


class DLNet(nn.Module):
    """Wrapper providing logits forward and pooled-penultimate features."""

    def __init__(self, net: nn.Module, family: str, feature_dim: int):
        super().__init__()
        self.net = net
        self.family = family            # 'vit' | 'cnn'
        self.feature_dim = feature_dim

    def forward(self, x):
        return self.net(x)

    @torch.no_grad()
    def features(self, x) -> torch.Tensor:
        net = self.net
        was_training = net.training
        net.eval()
        try:
            if self.family == "vit":
                feats = net.forward_head(net.forward_features(x),
                                         pre_logits=True)
            else:
                f = net.forward_features(x)
                if f.dim() == 4:
                    f = torch.nn.functional.adaptive_avg_pool2d(f, 1)
                feats = torch.flatten(f, 1)
        finally:
            if was_training:
                net.train()
        return feats


def _enable_grad_ckpt(net: nn.Module) -> None:
    """Recompute ViT activations in the backward pass (set_grad_checkpointing).

    Saves GBs of activation memory at ~20-30% extra compute — what makes
    vit_lora / retfound (and hybrids using them) fit on a 10 GB card.
    Opt out with GLAUCOMA_NO_GRAD_CKPT=1."""
    if os.environ.get("GLAUCOMA_NO_GRAD_CKPT", "") == "1":
        return
    try:
        net.set_grad_checkpointing(True)
        print("[registry] gradient checkpointing enabled "
              "(GLAUCOMA_NO_GRAD_CKPT=1 to disable)")
    except Exception:
        pass


def build_dl(name: str, pretrained: bool = True,
             lora_cfg: dict | None = None) -> DLNet:
    """name in DL_MODELS.  vit_lora: frozen ViT + LoRA on all block linears,
    trainable head (Paper 1).  CNNs: fully trainable (Paper 3 deep tuning)."""
    if name == "vit_lora":
        net, _ = _create_timm([VIT_ARCH], pretrained, num_classes=1)
        cfg = lora_cfg or {"rank": 8, "dropout": 0.1}
        for p in net.parameters():
            p.requires_grad_(False)
        net, n = inject_lora(net, r=cfg["rank"],
                             dropout=cfg.get("dropout", 0.1))
        for p in net.head.parameters():          # classification head trainable
            p.requires_grad_(True)
        _enable_grad_ckpt(net)
        return DLNet(net, "vit", 768)
    if name == "retfound":
        import os
        ck = os.environ.get("RETFOUND_CKPT")
        if not ck or not os.path.exists(ck):
            raise RuntimeError(
                "Set RETFOUND_CKPT to the path of RETFound_cfp_weights.pth")
        net, _ = _create_timm(["vit_large_patch16_224"], False, num_classes=1)
        net.global_pool = "avg"          # RETFound uses average pooling
        sd = torch.load(ck, map_location="cpu")
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        sd = {k: v for k, v in sd.items()
              if not k.startswith(("head", "decoder", "mask_token"))}
        net.load_state_dict(sd, strict=False)
        for p_ in net.parameters():
            p_.requires_grad_(False)
        net, _ = inject_lora(net, r=8, dropout=0.1)
        for p_ in net.head.parameters():
            p_.requires_grad_(True)
        _enable_grad_ckpt(net)
        return DLNet(net, "vit", 1024)
    if name in CNN_ARCHS:
        net, arch = _create_timm(CNN_ARCHS[name], pretrained, num_classes=1)
        fdim = FEATURE_DIMS.get(arch,
                                2048 if "resnet" in arch
                                else (2048 if "xception" in arch
                                      else 1024 if "vgg" in arch else 2048))
        return DLNet(net, "cnn", fdim)
    raise ValueError(f"Unknown DL model '{name}'. Choose from {DL_MODELS}.")


def trainable_parameters(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def total_parameters(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())
