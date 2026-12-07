"""Handcrafted descriptors for the hybrid framework (Paper 2, Sec. 3.4.1):
HOG (16x16 cells, 2x2 blocks, 9 bins -> 6084-d on 224 px) and an LBP
histogram (R=3, P=24 -> 26 bins)."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern


def _gray(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    return arr


def hog_feats(arr: np.ndarray) -> np.ndarray:
    g = _gray(arr)
    v = hog(g, orientations=9, pixels_per_cell=(16, 16),
            cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)
    return v.astype(np.float32)


def lbp_feats(arr: np.ndarray, points: int = 24, radius: int = 3,
              bins: int = 26) -> np.ndarray:
    g = _gray(arr)
    lbp = local_binary_pattern(g, P=points, R=radius, method="uniform")
    hist, _ = np.histogram(lbp, bins=bins, range=(0, points + 2),
                           density=True)
    return hist.astype(np.float32)


def handcrafted_features(arr: np.ndarray) -> np.ndarray:
    """arr: HxWx3 uint8 RGB (already preprocessed, 224x224)."""
    return np.concatenate([hog_feats(arr), lbp_feats(arr)])
