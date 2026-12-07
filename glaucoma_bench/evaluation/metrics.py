"""Evaluation metrics.

Threshold-dependent (Paper 2, Eq. 7-13): accuracy, sensitivity, specificity,
precision, F1, balanced accuracy, MCC.  Threshold-free (Paper 3's headline
metric): AUC.  Calibration (Paper 2, Eq. 14-15): Brier score, ECE (15 bins).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def ece_score(y_true, prob, bins: int = 15) -> float:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for m in range(bins):
        lo, hi = edges[m], edges[m + 1]
        mask = (p > lo) & (p <= hi) if m > 0 else (p >= lo) & (p <= hi)
        if mask.sum() == 0:
            continue
        acc = y[mask].mean()
        conf = p[mask].mean()
        ece += mask.sum() / len(p) * abs(acc - conf)
    return float(ece)


def compute_all(y_true, prob, threshold: float) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    pred = (p >= threshold).astype(int)

    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * sens / max(prec + sens, 1e-9)
    bal_acc = (sens + spec) / 2
    tp_tn = tp + tn + fp + fn
    mcc_den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / mcc_den if mcc_den > 0 else 0.0
    auc = (float(roc_auc_score(y, p)) if len(np.unique(y)) > 1
           else float("nan"))
    brier = float(np.mean((p - y) ** 2))

    return {
        "accuracy": (tp + tn) / max(tp_tn, 1),
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "f1": f1,
        "balanced_accuracy": bal_acc,
        "mcc": float(mcc),
        "auc": auc,
        "brier": brier,
        "ece": ece_score(y, p),
    }
