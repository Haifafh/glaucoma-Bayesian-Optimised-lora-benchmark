"""Shared utilities: seeding, device, IO helpers, timing."""
from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def save_rows_csv(rows: list[dict], path: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    ensure_dir(os.path.dirname(path) or ".")
    df.to_csv(path, index=False)
    return df


def save_json(obj, path: str) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


@contextmanager
def timer():
    t0 = time.perf_counter()
    yield lambda: time.perf_counter() - t0
