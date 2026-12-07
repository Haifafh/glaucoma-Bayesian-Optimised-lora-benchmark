"""Splitting strategies.

- stratified_split : 70/10/20 train/val/test per seed (Paper 2, Sec. 3.2.6)
- kfold_splits     : stratified 10-fold CV (Paper 3)
- carve_val        : small stratified validation carve-out used when no
                     official validation split exists (cross-testing / CV)
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

RATIOS = (0.7, 0.1, 0.2)


def stratified_split(labels, seed: int, ratios=RATIOS) -> dict[str, np.ndarray]:
    y = np.asarray(labels)
    idx = np.arange(len(y))
    test_frac = ratios[2]
    tr, te = train_test_split(idx, test_size=test_frac, random_state=seed,
                              stratify=y)
    val_frac = ratios[1] / (1.0 - test_frac)
    tr, va = train_test_split(tr, test_size=val_frac, random_state=seed,
                              stratify=y[tr])
    return {"train": tr, "val": va, "test": te}


def carve_val(labels, idx: np.ndarray, seed: int, frac: float = 0.1
              ) -> tuple[np.ndarray, np.ndarray]:
    """Split idx into (train, val) stratified by label."""
    y = np.asarray(labels)[idx]
    return train_test_split(idx, test_size=frac, random_state=seed,
                            stratify=y)


def kfold_splits(labels, k: int = 10, seed: int = 0) -> list[tuple]:
    y = np.asarray(labels)
    idx = np.arange(len(y))
    out = []
    # StratifiedKFold keeps class ratio per fold (Paper 3 used k = 10).
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr, te in skf.split(idx, y):
        out.append((tr, te))
    return out
