"""Statistical analysis.

- bootstrap_auc_ci  : 95% CI for the AUC via bootstrap resampling
                      (Paper 3: 1000 replications)
- mannwhitney_p     : Mann-Whitney U test p-value (Paper 3, Table 2)
- friedman_test     : Friedman omnibus test across models (Paper 2, Sec. 3.8)
- wilcoxon_holm     : pairwise Wilcoxon signed-rank with Holm-Bonferroni
                      correction (Paper 2, Sec. 3.8)
- aggregate_results : seed-aggregated mean +/- std tables
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_auc_ci(y_true, prob, n_boot: int = 1000, alpha: float = 0.05,
                     seed: int = 0) -> tuple[float, float]:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    if len(np.unique(y)) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    if not aucs:
        return (float("nan"), float("nan"))
    lo = float(np.quantile(aucs, alpha / 2))
    hi = float(np.quantile(aucs, 1 - alpha / 2))
    return (lo, hi)


def mannwhitney_p(y_true, y_pred) -> float:
    """Paper 3: compares the ground-truth label distribution with the model's
    thresholded label distribution."""
    try:
        return float(stats.mannwhitneyu(np.asarray(y_true),
                                        np.asarray(y_pred),
                                        alternative="two-sided").pvalue)
    except ValueError:
        return float("nan")


def _pivot(df: pd.DataFrame, metric: str):
    """Rows = observations (task x seed), columns = models."""
    keys = ["train_dataset", "eval_dataset", "preprocessing", "seed"]
    pv = df.pivot_table(index=keys, columns="model", values=metric)
    return pv.dropna()


def friedman_test(df: pd.DataFrame, metric: str = "auc") -> dict:
    pv = _pivot(df, metric)
    models = list(pv.columns)
    if len(models) < 3 or len(pv) < 3:
        return {"ok": False, "reason": "need >=3 models and >=3 observations"}
    try:
        stat, p = stats.friedmanchisquare(*[pv[m].values for m in models])
        return {"ok": True, "metric": metric, "chi2": float(stat),
                "p": float(p), "n_observations": int(len(pv)),
                "models": models}
    except Exception as e:
        return {"ok": False, "reason": str(e)}


def wilcoxon_holm(df: pd.DataFrame, metric: str = "auc",
                  alpha: float = 0.05) -> pd.DataFrame:
    pv = _pivot(df, metric)
    models = list(pv.columns)
    pairs, pvals = [], []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            a, b = pv[models[i]].values, pv[models[j]].values
            if np.allclose(a, b):
                p = 1.0
            else:
                try:
                    p = float(stats.wilcoxon(a, b).pvalue)
                except Exception:
                    p = 1.0
            pairs.append((models[i], models[j]))
            pvals.append(p)
    if not pairs:
        return pd.DataFrame()
    order = np.argsort(pvals)
    m = len(pvals)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order[::-1]):     # Holm-Bonferroni
        k = m - rank
        running = max(running, min(1.0, k * pvals[idx]))
        adjusted[idx] = running
    rows = [{"model_a": a, "model_b": b, "p_raw": p, "p_holm": adj,
             "significant": adj < alpha}
            for (a, b), p, adj in zip(pairs, pvals, adjusted)]
    return pd.DataFrame(rows).sort_values("p_holm")


def aggregate_results(df: pd.DataFrame, by=("model", "task",
                                            "preprocessing")) -> pd.DataFrame:
    metrics = ["accuracy", "auc", "balanced_accuracy", "mcc", "sensitivity",
               "specificity", "precision", "f1", "brier", "ece"]
    metrics = [m for m in metrics if m in df.columns]
    g = df.groupby(list(by))[metrics]
    mean, std = g.mean(), g.std().fillna(0)
    out = mean.round(4).astype(str) + " +/- " + std.round(4).astype(str)
    out.insert(0, "n_runs", g.size())
    return out.reset_index()
