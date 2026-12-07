"""Bayesian hyperparameter optimisation (Paper 1, Sec. 'Hyperparameters
tuning'): TPE (Bayesian) search over LoRA rank, dropout and learning rate,
maximising the validation F1-score; the scaling factor stays fixed at
alpha = 2 x rank.  Search space mirrors Paper 1 Table 5:
  rank in {8, 16, 32, 64}, dropout in {0.0, 0.1}, lr in [5e-6, 5e-4].
"""
from __future__ import annotations

import numpy as np
import torch

from ..models.registry import build_dl
from ..utils import seed_everything, save_json
from .engine import train_dl

RANK_CHOICES = [8, 16, 32, 64]
DROPOUT_CHOICES = [0.0, 0.1]
LR_LOW, LR_HIGH = 5e-6, 5e-4


def run_hpo(model_name: str, loaders_fn, device, n_trials: int,
            epochs: int, seed: int, out_path: str, pretrained: bool = True):
    """loaders_fn(lora_cfg) -> {'train': dl, 'val': dl} rebuilt per trial."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        lora_cfg = {
            "rank": trial.suggest_categorical("rank", RANK_CHOICES),
            "dropout": trial.suggest_categorical("dropout", DROPOUT_CHOICES),
            "lr": trial.suggest_float("lr", LR_LOW, LR_HIGH, log=True),
        }
        seed_everything(seed)
        net = build_dl(model_name, pretrained=pretrained,
                       lora_cfg=lora_cfg).to(device)
        loaders = loaders_fn(lora_cfg)
        _, history, _ = train_dl(net, loaders, device, epochs=epochs,
                                 lr=lora_cfg["lr"], opt_kind="adamw",
                                 seed=seed)
        best_f1 = max(history["val_f1"]) if history["val_f1"] else 0.0
        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return best_f1

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = {"rank": int(study.best_params["rank"]),
            "dropout": float(study.best_params["dropout"]),
            "lr": float(study.best_params["lr"]),
            "val_f1": float(study.best_value), "n_trials": n_trials}
    save_json(best, out_path)
    return best
