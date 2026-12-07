"""Experiment orchestration — the merged protocol of Papers 1-3.

Modes
-----
within  : stratified 70/10/20 split x seeds (Paper 2) + zero-shot ordered
          cross-dataset transfers onto the other datasets' test splits
          (Paper 2: 12 transfers), using the source's train statistics and
          the source-tuned threshold.
cv      : stratified 10-fold cross-validation (Paper 3), each fold with a
          10% stratified validation carve-out for threshold tuning.
lodo    : leave-one-dataset-out cross-testing (Paper 3): train on ALL images
          of the other datasets (plus a 10% validation carve-out), test on
          the full held-out dataset.

For vit_lora, Bayesian HPO (Paper 1: TPE over rank/dropout/lr, 20 trials,
validation F1 objective) runs once per (dataset, preprocessing) with the
first seed and the best configuration is reused for all seeds.
"""
from __future__ import annotations

import gc
import os
import time

import numpy as np
import pandas as pd
import torch


def _as_2d(X):
    """Normalise a per-image feature block to (n_samples, n_features)."""
    X = np.asarray(X)
    if X.ndim == 1:
        return X.reshape(-1, 1)
    if X.ndim > 2:
        return X.reshape(X.shape[0], -1)
    return X

def free_gpu(*objs) -> None:
    """Release model memory deterministically between trainings."""
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

from .cost import profile_dl
from .datasets.adapters import load_specs, discover
from .datasets.fundus import FundusDataset, compute_normalization_stats
from .datasets.splits import carve_val, kfold_splits, stratified_split
from .evaluation.metrics import compute_all
from .evaluation.stats import (bootstrap_auc_ci, mannwhitney_p)
from .models.hybrid import (HybridPipeline, extract_dl_features,
                            extract_handcrafted)
from .models.registry import CNN_ARCHS, build_dl
from .training.engine import (make_loader, predict_probs_tta, train_dl,
                              tune_threshold_mcc)
from .training.hpo import run_hpo
from .utils import ensure_dir, get_device, load_json, save_rows_csv

HYBRID_SOURCES = {
    "hybrid_vit": ("vit_lora",),
    "hybrid_resnet50": ("resnet50",),
    "hybrid_cnn_vit": ("resnet50", "vit_lora"),
    "hybrid_cnn_vit_handcrafted": ("resnet50", "vit_lora"),
}
HYBRID_HANDCRAFTED = set(HYBRID_SOURCES) & {"hybrid_cnn_vit_handcrafted"}
IS_DL = lambda m: m == "vit_lora" or m in CNN_ARCHS  # noqa: E731


class Benchmark:
    def __init__(self, args):
        self.args = args
        self.specs = load_specs(args.config)
        self.device = get_device()
        self.results: list[dict] = []
        self._data_cache: dict = {}
        self._stats_cache: dict = {}
        self._hpo_cache: dict = {}
        self._feat_cache: dict = {}      # (ds, prep, seed, src) -> feats+nets
        self.out = args.out
        ensure_dir(self.out)
        ensure_dir(os.path.join(self.out, "preds"))
        ensure_dir(os.path.join(self.out, "hpo"))
        print(f"[device] {torch.cuda.get_device_name(0) if self.device.type == 'cuda' else 'CPU'}")

    # ------------------------------------------------------------------ data
    def data(self, name: str):
        if name not in self._data_cache:
            paths, labels = discover(self.specs[name])
            self._data_cache[name] = (list(paths), np.asarray(labels))
            n0 = int((np.asarray(labels) == 0).sum())
            print(f"[data] {name}: {len(paths)} images "
                  f"(normal={n0}, glaucoma={len(labels) - n0})")
        return self._data_cache[name]

    def stats_for(self, name: str, prep: str) -> dict:
        key = (name, prep)
        if key not in self._stats_cache:
            paths, labels = self.data(name)
            splits = stratified_split(labels, self.args.seeds[0])
            train_paths = [paths[i] for i in splits["train"]]
            self._stats_cache[key] = compute_normalization_stats(
                train_paths, prep, img_size=self.args.img_size)
        return self._stats_cache[key]

    def make_dsets(self, paths, labels, idx, prep, stats, val_idx=None,
                   tta=False):
        sub = lambda ii: ([paths[i] for i in ii],
                          [labels[i] for i in ii])  # noqa: E731
        p_tr, l_tr = sub(idx)
        d = {"train": FundusDataset(p_tr, l_tr, prep, True, stats,
                                    self.args.img_size),
             "test": FundusDataset(p_tr, l_tr, prep, False, stats,
                                   self.args.img_size)}
        if val_idx is not None:
            p_v, l_v = sub(val_idx)
            d["val"] = FundusDataset(p_v, l_v, prep, False, stats,
                                     self.args.img_size)
        if tta:
            d["tta"] = FundusDataset(p_tr, l_tr, prep, True, stats,
                                     self.args.img_size)
        return d

    @staticmethod
    def loaders(dsets, batch_size, workers, balanced_train=True):
        return {
            "train": make_loader(dsets["train"], batch_size, True,
                                 balanced_train, workers),
            "val": make_loader(dsets["val"], batch_size, False, False,
                               workers),
        }

    # ------------------------------------------------------------------ HPO
    def hpo_best(self, ds: str, prep: str):
        key = (ds, prep)
        if key in self._hpo_cache:
            return self._hpo_cache[key]
        path = os.path.join(self.out, "hpo", f"{ds}_{prep}_vit_lora.json")
        if os.path.isfile(path):
            best = load_json(path)
            print(f"[HPO] cached config for {ds}/{prep}: {best}")
        elif self.args.hpo > 0:
            print(f"[HPO] vit_lora on {ds}/{prep}: {self.args.hpo} "
                  f"Bayesian (TPE) trials, objective = validation F1")
            paths, labels = self.data(ds)
            splits = stratified_split(labels, self.args.seeds[0])
            stats = self.stats_for(ds, prep)

            def loaders_fn(cfg):
                d = self.make_dsets(paths, labels, splits["train"], prep,
                                    stats, splits["val"])
                return self.loaders(d, self.args.batch_size,
                                    self.args.workers)

            best = run_hpo("vit_lora", loaders_fn, self.device,
                           self.args.hpo, self.args.hpo_epochs,
                           self.args.seeds[0], path,
                           pretrained=not self.args.no_pretrained)
            print(f"[HPO] best {ds}/{prep}: {best}")
        else:
            best = None
        self._hpo_cache[key] = best
        return best

    # -------------------------------------------------------- feature banks
    def feat_bank(self, ds: str, prep: str, seed: int, sources,
                  splits: dict):
        """Fine-tune each source backbone on the (ds, prep, seed) train split
        and extract pooled penultimate features for all splits.  Nets are
        cached on CPU (moved to the GPU only while featurising) so hybrid
        ablation variants in one invocation share the same backbones without
        stacking dead models in VRAM; features are cached in memory too."""
        paths, labels = self.data(ds)
        stats = self.stats_for(ds, prep)
        parts = {s: [] for s in splits}
        nets: dict = {}
        for src in sources:
            key = (ds, prep, seed, src)
            if key in self._feat_cache:
                cached = self._feat_cache[key]
                nets[src] = cached["net"]
                for s in splits:
                    parts[s].append((src, cached["feats"][s]))
                continue
            print(f"[hybrid] fine-tuning {src} on {ds}/{prep} seed {seed}")
            dsets = self.make_dsets(paths, labels, splits["train"], prep,
                                    stats, splits["val"])
            net = build_dl(src, pretrained=not self.args.no_pretrained
                           ).to(self.device)
            lds = self.loaders(dsets, self.args.batch_size,
                               self.args.workers)
            best_state, _, _ = train_dl(net, lds, self.device,
                                        epochs=self.args.hybrid_epochs,
                                        lr=1e-4, opt_kind="adamw", seed=seed)
            net.load_state_dict(best_state)
            feats = {}
            for s, idx in splits.items():
                d_s = FundusDataset([paths[i] for i in idx],
                                    [labels[i] for i in idx], prep, False,
                                    stats, self.args.img_size)
                l_s = make_loader(d_s, self.args.batch_size, False, False,
                                  self.args.workers)
                feats[s] = extract_dl_features(net, l_s, self.device)
            net.cpu()                      # keep only one backbone in VRAM
            for old in [k for k in self._feat_cache   # drop dead seeds
                        if k[0] == ds and k[1] == prep
                        and k[3] == src and k[2] != seed]:
                del self._feat_cache[old]
            self._feat_cache[key] = {"feats": feats, "net": net}
            nets[src] = net                # same object, now on CPU
            for s in splits:
                parts[s].append((src, feats[s]))
        return {"parts": parts, "nets": nets}

    def featurize_with(self, bank_nets: dict, sources, paths, labels, idx,
                       prep, stats, handcrafted: bool) -> np.ndarray:
        parts = []
        for src in sources:
            n = bank_nets[src].to(self.device)   # cached nets live on CPU
            d = FundusDataset([paths[i] for i in idx],
                              [labels[i] for i in idx], prep, False, stats,
                              self.args.img_size)
            l = make_loader(d, self.args.batch_size, False, False,
                            self.args.workers)
            parts.append(extract_dl_features(n, l, self.device))
            n.cpu()
        if handcrafted:
            parts.append(extract_handcrafted([paths[i] for i in idx], prep,
                                             self.args.img_size))
        return np.concatenate([_as_2d(p) for p in parts], axis=1)

    # ------------------------------------------------------- train +  eval
    def train_and_eval(self, model: str, train_ds: str, prep: str, seed: int,
                       splits: dict, jobs: list, hpo_ds: str | None = None):
        paths, labels = self.data(train_ds)
        stats = self.stats_for(train_ds, prep)
        task = jobs[0].get("task", "within")
        row_base = {"model": model, "task": task, "train_dataset": train_ds,
                    "preprocessing": prep, "seed": seed}
        hpo = self.hpo_best(hpo_ds or train_ds, prep) if model == "vit_lora" \
            else None
        lr = hpo["lr"] if hpo else (self.args.lr or 1e-4)

        if IS_DL(model) or model == "retfound":
            dsets = self.make_dsets(paths, labels, splits["train"], prep,
                                    stats, splits["val"], tta=True)
            net = build_dl(model, pretrained=not self.args.no_pretrained,
                           lora_cfg=hpo).to(self.device)
            lds = self.loaders(dsets, self.args.batch_size,
                               self.args.workers)
            t0 = time.perf_counter()
            best_state, _, epoch_t = train_dl(
                net, lds, self.device, epochs=self.args.epochs, lr=lr,
                opt_kind="sgd" if model in CNN_ARCHS else "adamw", seed=seed)
            net.load_state_dict(best_state)
            train_time = time.perf_counter() - t0
            prof = profile_dl(net, self.device, self.args.img_size)
            thr = tune_threshold_mcc(
                dsets["val"].labels,
                predict_probs_tta(net, [lds["val"]], self.device))
            p_te = [paths[i] for i in splits["test"]]
            l_te = [labels[i] for i in splits["test"]]
            test_loaders = [make_loader(
                FundusDataset(p_te, l_te, prep, False, stats,
                              self.args.img_size),
                self.args.batch_size, False, False, self.args.workers)]
            if self.args.tta > 0:
                d_tta = FundusDataset(p_te, l_te, prep, True, stats,
                                      self.args.img_size)
                test_loaders += [
                    make_loader(d_tta, self.args.batch_size, False, False,
                                self.args.workers)
                    for _ in range(self.args.tta)]
            probs_src = predict_probs_tta(net, test_loaders, self.device)
            for job in jobs:
                if job["name"] == train_ds:
                    probs, y = probs_src, labels[job["idx"]]
                else:
                    probs = self._predict_net_on(
                        net, job["paths"], job["labels"], job["idx"], prep,
                        stats)
                    y = job["labels"][job["idx"]]
                self._record(row_base, job, y, probs, thr, prof, train_time,
                             epoch_t, hpo)
            free_gpu(net)
            net = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            return

        # ------------------------------------------------------ hybrid RF
        sources = HYBRID_SOURCES[model]
        use_hand = model in HYBRID_HANDCRAFTED
        bank = self.feat_bank(train_ds, prep, seed, sources, splits)
        if use_hand:
            hc = extract_handcrafted([paths[i] for i in splits["train"]],
                                     prep, self.args.img_size)
            bank["parts"]["train"].append(("handcrafted", hc))
            hcv = extract_handcrafted([paths[i] for i in splits["val"]],
                                      prep, self.args.img_size)
            bank["parts"]["val"].append(("handcrafted", hcv))
            hct = extract_handcrafted([paths[i] for i in splits["test"]],
                                      prep, self.args.img_size)
            bank["parts"]["test"].append(("handcrafted", hct))
        Xtr = np.concatenate([_as_2d(X) for _, X in bank["parts"]["train"]], axis=1)
        Xva = np.concatenate([_as_2d(X) for _, X in bank["parts"]["val"]], axis=1)
        Xte = np.concatenate([_as_2d(X) for _, X in bank["parts"]["test"]], axis=1)
        ytr, yva = labels[splits["train"]], labels[splits["val"]]
        pipe = HybridPipeline(self.args.mrmr_retention, self.args.rf_trees,
                              seed)
        t0 = time.perf_counter()
        pipe.fit(Xtr, ytr)
        fit_time = time.perf_counter() - t0
        thr = tune_threshold_mcc(yva, pipe.predict_proba(Xva))
        prof = {"params_total_m": None, "params_trainable_m": None,
                "infer_ms": None}
        for job in jobs:
            if job["name"] == train_ds:
                X, y = Xte, labels[job["idx"]]
            else:
                X = self.featurize_with(bank["nets"], sources, job["paths"],
                                        job["labels"], job["idx"], prep,
                                        stats, use_hand)
                y = job["labels"][job["idx"]]
            self._record(row_base, job, y, pipe.predict_proba(X), thr, prof,
                         fit_time, None, hpo,
                         features_kept=pipe.features_kept)

    def _predict_net_on(self, net, paths, labels, idx, prep, stats):
        """Zero-shot probabilities of a trained net on another dataset's
        images (same preprocessing, source train statistics)."""
        ds = FundusDataset([paths[i] for i in idx], [labels[i] for i in idx],
                           prep, False, stats, self.args.img_size)
        loader = make_loader(ds, self.args.batch_size, False, False,
                             self.args.workers)
        return predict_probs_tta(net, [loader], self.device)

    # -------------------------------------------------------------- records
    def _record(self, row_base, job, y, probs, thr, prof, train_time,
                epoch_time, hpo, features_kept=None):
        y = np.asarray(y).astype(int)
        m = compute_all(y, probs, thr)
        pred = (np.asarray(probs) >= thr).astype(int)
        auc_lo, auc_hi = bootstrap_auc_ci(y, probs, seed=int(row_base["seed"]))
        row = dict(row_base)
        row.update({
            "eval_dataset": job["name"],
            "n_test": len(y),
            "threshold": round(float(thr), 4),
            **{k: round(v, 4) for k, v in m.items()},
            "auc_ci95": f"[{auc_lo:.4f}, {auc_hi:.4f}]",
            "mannwhitney_p": round(mannwhitney_p(y, pred), 4),
            "train_time_s": round(train_time, 1),
            "epoch_time_s": round(epoch_time, 2) if epoch_time else None,
            "params_total_m": prof.get("params_total_m"),
            "params_trainable_m": prof.get("params_trainable_m"),
            "infer_ms": prof.get("infer_ms"),
            "features_kept": features_kept,
            "hpo_rank": hpo["rank"] if hpo else None,
            "hpo_dropout": hpo["dropout"] if hpo else None,
            "hpo_lr": hpo["lr"] if hpo else None,
            "hpo_val_f1": hpo["val_f1"] if hpo else None,
        })
        self.results.append(row)
        tag = (f"{row_base['task']}_{row_base['model']}_"
               f"{row_base['train_dataset']}-{job['name']}_"
               f"{row_base['preprocessing']}_s{row_base['seed']}")
        pd.DataFrame({"y_true": y, "prob": probs}).to_csv(
            os.path.join(self.out, "preds", tag + ".csv"), index=False)

    # ---------------------------------------------------------------- modes
    def run_within(self, model: str, ds: str, prep: str):
        paths, labels = self.data(ds)
        for seed in self.args.seeds:
            splits = stratified_split(labels, seed)
            jobs = [{"name": ds, "paths": paths, "labels": labels,
                     "idx": splits["test"], "task": "within"}]
            for other in self.args.datasets:
                if other == ds:
                    continue
                op, ol = self.data(other)
                osp = stratified_split(ol, seed)
                jobs.append({"name": other, "paths": op, "labels": ol,
                             "idx": osp["test"], "task": "transfer"})
            self.train_and_eval(model, ds, prep, seed, splits, jobs)

    def run_lodo(self, model: str, target: str, prep: str):
        pool_paths, pool_labels = [], []
        for other in self.args.datasets:
            if other == target:
                continue
            p, l = self.data(other)
            pool_paths += list(p)
            pool_labels += list(l)
        pool_labels = np.asarray(pool_labels)
        pseudo = f"LODO::{target}"
        self._data_cache[pseudo] = (pool_paths, pool_labels)
        paths_t, labels_t = self.data(target)
        for seed in self.args.seeds:
            splits = stratified_split(pool_labels, seed)
            splits["test"] = np.arange(len(paths_t))
            jobs = [{"name": target, "paths": paths_t, "labels": labels_t,
                     "idx": splits["test"], "task": "lodo"}]
            self.train_and_eval(model, pseudo, prep, seed, splits, jobs,
                                hpo_ds=target)
        del self._data_cache[pseudo]

    def run_cv(self, model: str, ds: str, prep: str):
        paths, labels = self.data(ds)
        folds = kfold_splits(labels, k=self.args.kfold,
                             seed=self.args.seeds[0])
        for f, (tr, te) in enumerate(folds):
            tr2, va = carve_val(labels, tr, self.args.seeds[0], frac=0.1)
            splits = {"train": tr2, "val": va, "test": te}
            jobs = [{"name": ds, "paths": paths, "labels": labels,
                     "idx": te, "task": "cv"}]
            self.train_and_eval(model, ds, prep, f, splits, jobs,
                                hpo_ds=ds)

    # ------------------------------------------------------------------ run
    def run(self):
        # Skip datasets whose root folder is missing (warn instead of crash)
        available = []
        for name in self.args.datasets:
            root = self.specs[name].root
            if os.path.isdir(root):
                available.append(name)
            else:
                print(f"[WARN] dataset '{name}': root '{root}' not found — "
                      f"SKIPPED (download it or fix its root in config.yaml)")
        if not available:
            raise SystemExit(
                "No datasets available under the configured roots. "
                "See README section 'Datasets'.")
        if len(available) < len(self.args.datasets):
            print(f"[data] running on: {available}")
        self.args.datasets = available

        t0 = time.perf_counter()
        for model in self.args.models:
            for ds in self.args.datasets:
                for prep in self.args.preprocessing:
                    if "within" in self.args.modes:
                        self.run_within(model, ds, prep)
                    if "lodo" in self.args.modes:
                        self.run_lodo(model, ds, prep)
                    if "cv" in self.args.modes:
                        self.run_cv(model, ds, prep)
                    self.flush()
        print(f"[done] {len(self.results)} evaluation records in "
              f"{(time.perf_counter() - t0) / 60:.1f} min -> "
              f"{os.path.join(self.out, 'results_per_run.csv')}")

    def flush(self):
        if self.results:
            save_rows_csv(self.results,
                          os.path.join(self.out, "results_per_run.csv"))
