"""Optic-disc ROI localisation and cropping (Paper 2 Sec. 3.3 / Paper 3).

Priority order:
  1. an explicitly provided optic-disc mask (centroid + equivalent radius);
  2. an intensity heuristic (brightest blob = optic disc) on the green channel;
  3. a central fallback crop when localisation fails.
The crop window is 1.5 x the disc radius (Paper 3: "bounding box of 1.5 times
the optic disc radius").
"""
from __future__ import annotations

import cv2
import numpy as np

CROP_FACTOR = 1.5


def _largest_component(mask: np.ndarray) -> np.ndarray:
    num, lab = cv2.connectedComponents(mask.astype(np.uint8))
    if num <= 2:
        return mask.astype(np.uint8)
    sizes = [(lab == i).sum() for i in range(1, num)]
    return (lab == (int(np.argmax(sizes)) + 1)).astype(np.uint8)


def locate_disc_heuristic(arr: np.ndarray) -> tuple[float, float, float] | None:
    """Return (cx, cy, radius) of the brightest circular blob, or None."""
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (31, 31), 0)
    thr = np.percentile(blur, 99.7)
    mask = (blur >= thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = _largest_component(mask)
    area = int(mask.sum())
    if area < 40:
        return None
    ys, xs = np.nonzero(mask)
    r = float(np.sqrt(area / np.pi))
    return float(xs.mean()), float(ys.mean()), r


def locate_disc_from_mask(mask: np.ndarray) -> tuple[float, float, float] | None:
    mask = (mask > 0).astype(np.uint8)
    mask = _largest_component(mask)
    area = int(mask.sum())
    if area < 40:
        return None
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean()), float(np.sqrt(area / np.pi))


def crop_disc(arr: np.ndarray, disc_mask: np.ndarray | None = None,
              factor: float = CROP_FACTOR) -> np.ndarray:
    """Crop a square ROI around the optic disc; falls back to the heuristic,
    then to a central crop."""
    h, w = arr.shape[:2]
    loc = None
    if disc_mask is not None:
        loc = locate_disc_from_mask(disc_mask)
    if loc is None:
        loc = locate_disc_heuristic(arr)
    if loc is None:
        side = int(0.6 * min(h, w))          # central fallback
        cy, cx = h // 2, w // 2
        r = side / (2 * factor)
    else:
        cx, cy, r = loc
    side = int(min(2 * r * factor, min(h, w)))
    side = max(side, 32)
    x0 = int(np.clip(cx - side / 2, 0, w - side))
    y0 = int(np.clip(cy - side / 2, 0, h - side))
    return arr[y0:y0 + side, x0:x0 + side]
