"""mRMR feature selection (Paper 2, Eq. 3) — incremental greedy MID variant.

Relevance = ANOVA F-statistic between feature and class label; redundancy =
mean absolute Pearson correlation with the already-selected features.  The
selection runs on the training partition only (Paper 2, Sec. 3.4.1).
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_selection import f_classif


def mrmr_select(X: np.ndarray, y: np.ndarray, k: int,
                verbose: bool = False) -> list[int]:
    n, d = X.shape
    k = min(k, d)
    Xs = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-8)
    F, _ = f_classif(Xs, y)
    F = np.nan_to_num(F, nan=0.0, posinf=0.0)
    selected: list[int] = []
    redundancy = np.zeros(d)
    remaining = np.ones(d, dtype=bool)
    for step in range(k):
        score = np.where(remaining, F - (redundancy / max(len(selected), 1)),
                         -np.inf)
        j = int(np.argmax(score))
        selected.append(j)
        remaining[j] = False
        # add |corr| of every remaining feature with the newly selected one
        col = Xs[:, j]
        corr = np.abs(Xs.T @ col) / n
        corr[j] = 0.0
        redundancy += corr
        if verbose and (step + 1) % 200 == 0:
            print(f"  mRMR {step + 1}/{k}", flush=True)
    return selected
