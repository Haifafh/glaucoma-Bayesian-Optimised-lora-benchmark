"""Computational cost profiling (Paper 2, Sec. 3.9): parameter count,
inference latency per image, training time per epoch."""
from __future__ import annotations

import time

import torch

from .models.registry import total_parameters, trainable_parameters


def profile_dl(net, device, img_size: int = 224, n: int = 20) -> dict:
    net.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    with torch.no_grad():
        for _ in range(3):
            net(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            net(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) / n * 1000.0
    return {
        "params_total_m": total_parameters(net) / 1e6,
        "params_trainable_m": trainable_parameters(net) / 1e6,
        "infer_ms": round(latency_ms, 3),
    }
