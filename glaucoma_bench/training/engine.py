"""Training and inference engine (unified policy, Paper 2 Table 4).

- Weighted BCE loss with inverse-class-frequency weights
- Balanced sampling (WeightedRandomSampler)
- Checkpoint selection on best validation F1
- Test-time augmentation (averaging sigmoid outputs over K stochastic views)
- Validation threshold tuned to maximise MCC (Paper 2, Eq. 6)
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler


def class_weight_tensor(labels) -> torch.Tensor:
    y = np.asarray(labels).astype(int)
    cnt = np.bincount(y, minlength=2)
    w = len(y) / (2.0 * np.maximum(cnt, 1))
    return torch.tensor(w, dtype=torch.float32)


def balanced_sampler(labels) -> WeightedRandomSampler:
    y = np.asarray(labels).astype(int)
    cnt = np.bincount(y, minlength=2)
    w = 1.0 / np.maximum(cnt[y], 1)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                 num_samples=len(y), replacement=True)


def make_loader(ds, batch_size: int, shuffle: bool, balanced: bool = False,
                num_workers: int = 2) -> DataLoader:
    sampler = balanced_sampler(ds.labels) if (balanced and shuffle) else None
    return DataLoader(ds, batch_size=batch_size,
                      shuffle=(shuffle and sampler is None),
                      sampler=sampler, num_workers=num_workers,
                      persistent_workers=(num_workers > 0),
                      pin_memory=torch.cuda.is_available())


def enable_grad_checkpointing(net) -> bool:
    """Enable activation checkpointing for timm backbones (ViT etc.).
    Cuts training activation memory ~3-4x with ~20% speed cost."""
    core = getattr(net, "net", net)
    if hasattr(core, "set_grad_checkpointing"):
        try:
            core.set_grad_checkpointing(enable=True)
            return True
        except Exception:
            pass
    return False


def train_dl(net, loaders: dict, device, epochs: int, lr: float,
             opt_kind: str = "adamw", seed: int = 0,
             balanced: bool = True) -> tuple[dict, dict, float]:
    """loaders: {'train': dl, 'val': dl}.  Returns (best_state, history,
    mean_epoch_time_s).  Checkpoint = best validation F1 (Paper 1's model
    selection criterion)."""
    y_train = np.asarray(loaders["train"].dataset.labels).astype(int)
    cnt = np.bincount(y_train, minlength=2)
    w_all = len(y_train) / (2.0 * np.maximum(cnt, 1))   # inverse class freq
    w0, w1 = float(w_all[0]), float(w_all[1])
    if enable_grad_checkpointing(net) and device.type == "cuda":
        print("[mem] gradient checkpointing enabled (batch size unchanged)")
    params = [p for p in net.parameters() if p.requires_grad]
    if opt_kind == "sgd":
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)  # Paper 3
    else:
        optimizer = torch.optim.AdamW(params, lr=lr)
    best_f1, best_state = -1.0, copy.deepcopy(net.state_dict())
    history = {"train_loss": [], "val_f1": [], "val_auc": []}
    epoch_times = []
    for _ in range(epochs):
        t0 = time.perf_counter()
        net.train()
        losses = []
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(
                device, non_blocking=True).float().unsqueeze(1)
            optimizer.zero_grad()
            w_vec = (w1 * y + w0 * (1.0 - y))            # per-sample weights
            logits = net(x)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, y, weight=w_vec)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if not torch.isfinite(loss):
                raise RuntimeError("loss became non-finite during training")
        # validation
        net.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, y in loaders["val"]:
                p = torch.sigmoid(net(x.to(device))).cpu().numpy().ravel()
                ys.append(y.numpy()); ps.append(p)
        yv = np.concatenate(ys); pv = np.concatenate(ps)
        val_f1 = f1_score(yv, (pv >= 0.5).astype(int), zero_division=0)
        try:
            from sklearn.metrics import roc_auc_score
            val_auc = roc_auc_score(yv, pv) if len(np.unique(yv)) > 1 else 0.5
        except Exception:
            val_auc = 0.5
        history["train_loss"].append(float(np.mean(losses)))
        history["val_f1"].append(float(val_f1))
        history["val_auc"].append(float(val_auc))
        epoch_times.append(time.perf_counter() - t0)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(net.state_dict())
    return best_state, history, float(np.mean(epoch_times))


def probs_from_loader(net, loader: DataLoader, device) -> np.ndarray:
    net.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(torch.sigmoid(net(x.to(device))).cpu().numpy().ravel())
    return np.concatenate(out).astype(np.float64)


def predict_probs_tta(net, loaders: list[DataLoader], device) -> np.ndarray:
    """Average sigmoid outputs over TTA views (Paper 2, Eq. 5)."""
    return np.mean([probs_from_loader(net, l, device) for l in loaders],
                   axis=0)


def mcc_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if den == 0:
        return 0.0
    return (tp * tn - fp * fn) / den


def tune_threshold_mcc(y_val, prob_val) -> float:
    """tau* = argmax MCC over the validation set (Paper 2, Eq. 6)."""
    cands = np.unique(np.round(np.asarray(prob_val), 4))
    cands = np.unique(np.concatenate([cands, [0.5], [0.0], [1.0]]))
    best_thr, best_mcc = 0.5, -2.0
    for t in cands:
        m = mcc_score(y_val, (np.asarray(prob_val) >= t).astype(int))
        if m > best_mcc:
            best_mcc, best_thr = m, float(t)
    return best_thr
