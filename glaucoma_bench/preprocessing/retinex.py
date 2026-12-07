"""Multi-Scale Retinex with Colour Restoration (MSRCR).

Paper 2, Eq. (1)-(2): single-scale Retinex response with Gaussian surround
function, combined over scales S = {15, 80, 250} with uniform weights 1/3,
followed by colour restoration.  Implemented with OpenCV Gaussian blurs on
float32 images.  Output is per-image min-max normalised to uint8.
"""
from __future__ import annotations

import cv2
import numpy as np

SCALES = (15, 80, 250)
WEIGHT = 1.0 / 3.0


def msrcr(arr: np.ndarray, scales=SCALES, restore: bool = True) -> np.ndarray:
    """arr: HxWx3 uint8 RGB.  Returns HxWx3 uint8 RGB."""
    img = arr.astype(np.float32) + 1.0
    log_img = np.log(img)
    resp = np.zeros_like(log_img)
    for s in scales:
        blur = cv2.GaussianBlur(img, (0, 0), sigmaX=s, sigmaY=s)
        resp += WEIGHT * (log_img - np.log(blur + 1.0))
    if restore:
        intensity = img.sum(axis=2, keepdims=True)
        crf = np.log(125.0 * img / intensity + 1.0)
        resp = resp + crf
    # per-channel min-max normalisation back to 0..255
    out = np.empty_like(resp)
    for c in range(resp.shape[2]):
        ch = resp[:, :, c]
        lo, hi = ch.min(), ch.max()
        out[:, :, c] = (ch - lo) / max(hi - lo, 1e-6) * 255.0
    return out.astype(np.uint8)
