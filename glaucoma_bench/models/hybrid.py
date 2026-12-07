"""Hybrid deep–handcrafted Random-Forest pipeline (Paper 2, Framework 1).

Learned features (ViT+LoRA and/or fine-tuned CNN penultimate embeddings) are
concatenated with optional handcrafted descriptors (HOG + LBP), standardized
with training-partition statistics, reduced by mRMR, and classified with a
class-balanced Random Forest.  This module also provides the feature
extraction helpers used by the runner to build the feature bank.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from .features import handcrafted_features
from .mrmr import mrmr_select


class HybridPipeline:
    def __init__(self, retention: float = 0.2, rf_trees: int = 500, seed: int = 0):
        self.retention = retention
        self.rf_trees = rf_trees
        self.seed = seed

    def fit(self, Xtr: np.ndarray, ytr: np.ndarray):
        self.scaler = StandardScaler().fit(Xtr)
        Xs = self.scaler.transform(Xtr)
        self.n_features_in = Xs.shape[1]
        self.k = max(2, int(round(self.retention * Xs.shape[1])))
        self.selected = mrmr_select(Xs, ytr, self.k)
        self.rf = RandomForestClassifier(
            n_estimators=self.rf_trees, class_weight="balanced",
            n_jobs=-1, random_state=self.seed)
        self.rf.fit(Xs[:, self.selected], ytr)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)[:, self.selected]
        proba = self.rf.predict_proba(Xs)
        cols = list(self.rf.classes_)
        return proba[:, cols.index(1)].astype(np.float64)

    @property
    def features_kept(self) -> int:
        return len(self.selected)


def extract_dl_features(net, loader: DataLoader, device) -> np.ndarray:
    """Penultimate pooled features for every sample in the loader."""
    out = []
    for x, _ in loader:
        out.append(net.features(x.to(device)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def extract_handcrafted(paths, prep: str, img_size: int = 224) -> np.ndarray:
    """HOG + LBP on the preprocessed (and resized) image."""
    from ..datasets.fundus import apply_prep
    out = []
    for p in paths:
        arr = np.asarray(Image.open(p).convert("RGB"))
        arr = apply_prep(arr, prep)
        arr = np.asarray(Image.fromarray(arr).resize((img_size, img_size)))
        out.append(handcrafted_features(arr))
    return np.stack(out).astype(np.float32)
