"""PyTorch dataset over discovered fundus images with preprocessing modes."""
from __future__ import annotations

import cv2
cv2.setNumThreads(0)        # avoid fork deadlocks in DataLoader workers
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ..preprocessing.retinex import msrcr as _msrcr
from ..preprocessing.roi import crop_disc
from .transforms import make_transform

# Process-wide cache: filled once in the MAIN process (workers fork with
# it via copy-on-write), keyed by (path, prep, size).
_PREP_CACHE: dict = {}


def apply_prep(arr: np.ndarray, mode: str) -> np.ndarray:
    """mode in {raw, roi, retinex, roi_retinex}; arr = HxWx3 uint8 RGB."""
    if mode in ("roi", "roi_retinex"):
        arr = crop_disc(arr)
    if mode in ("retinex", "roi_retinex"):
        arr = _msrcr(arr)
    return arr


class FundusDataset(Dataset):
    def __init__(self, paths, labels, prep: str = "raw", train: bool = False,
                 stats: dict | None = None, img_size: int = 224):
        assert prep in ("raw", "roi", "retinex", "roi_retinex")
        self.paths = list(paths)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.prep = prep
        self.transform = make_transform(stats, train=train)
        self.img_size = img_size
        if prep != "raw":                       # one-time warm-up, main process
            todo = [p for p in self.paths
                    if (p, prep, img_size) not in _PREP_CACHE]
            if todo:
                print(f"[prep] warming {prep} cache: {len(todo)} images "
                      f"(one-time, please wait) ...", flush=True)
                for p in todo:
                    self._proc_path(p, prep, img_size)

    def __len__(self):
        return len(self.paths)

    def _proc_path(self, path, prep, img_size):
        img = Image.open(path).convert("RGB")
        arr = apply_prep(np.asarray(img), prep)
        pil = Image.fromarray(arr)
        t = torch.as_tensor(np.array(pil)).permute(2, 0, 1).float() / 255.0
        t = torch.nn.functional.interpolate(
            t.unsqueeze(0), size=(img_size, img_size),
            mode="bilinear", align_corners=False).squeeze(0)
        _PREP_CACHE[(path, prep, img_size)] = t.to(torch.float16)

    def __getitem__(self, i):
        key = (self.paths[i], self.prep, self.img_size)
        if key not in _PREP_CACHE:              # safety net for raw-ish paths
            self._proc_path(*key)
        t = self.transform(_PREP_CACHE[key].float())
        return t, self.labels[i]


def compute_normalization_stats(paths, prep: str, img_size: int = 224,
                                max_images: int = 400) -> dict:
    """Channel means/stds computed on the TRAIN partition only (Paper 2,
    Sec. 3.3) and cached by the caller."""
    idx = np.linspace(0, len(paths) - 1, min(len(paths), max_images)).astype(int)
    acc = np.zeros((3,), dtype=np.float64)
    sq = np.zeros((3,), dtype=np.float64)
    n = 0
    for i in idx:
        arr = np.asarray(Image.open(paths[i]).convert("RGB"))
        arr = apply_prep(arr, prep)
        a = np.asarray(Image.fromarray(arr).resize((img_size, img_size)),
                       dtype=np.float64) / 255.0
        acc += a.reshape(-1, 3).mean(axis=0)
        sq += (a.reshape(-1, 3) ** 2).mean(axis=0)
        n += 1
    mean = acc / n
    std = np.sqrt(np.maximum(sq / n - mean ** 2, 1e-8))
    return {"mean": [round(float(m), 6) for m in mean],
            "std": [round(float(s), 6) for s in std]}
