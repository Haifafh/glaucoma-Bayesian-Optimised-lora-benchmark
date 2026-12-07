"""Transforms: preprocessing ablation modes + uniform augmentation policy.

Preprocessing configurations (Paper 2, Sec. 3.3): raw / roi / retinex /
roi_retinex.  Augmentation (Paper 2, Sec. 3.2.7, applied to training split
only): h-flip p=.5, v-flip p=.5, rotation ±15°, brightness ±0.2, contrast
±0.2, additive Gaussian noise with sigma ~ U[0, 0.05].
"""
from __future__ import annotations

import numpy as np
import torch
from torchvision import transforms as T

PREP_MODES = ("raw", "roi", "retinex", "roi_retinex")


class AddGaussianNoise(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sigma = float(torch.empty(1).uniform_(0.0, 0.05))
        return x + torch.randn_like(x) * sigma


def make_transform(stats: dict | None = None, train: bool = False):
    """stats: {'mean': [r,g,b], 'std': [r,g,b]} computed on the training
    partition; applied to every split to prevent information leakage."""
    layers = []
    if train:
        layers += [
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            AddGaussianNoise(),
        ]
    if stats is not None:
        layers.append(T.Normalize(mean=stats["mean"], std=stats["std"]))
    return T.Compose(layers)
