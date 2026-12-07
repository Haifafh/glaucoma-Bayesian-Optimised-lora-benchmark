#!/usr/bin/env python3
"""Glaucoma-LoRA Benchmark — CLI entry point.

Examples
--------
# smoke self-test on synthetic data (no downloads needed)
python run_benchmark.py --smoke

# Paper-1 recipe: ViT+LoRA with 20-trial Bayesian HPO, within + transfers
python run_benchmark.py --models vit_lora --datasets rim_one drishti_gs hygd origa acrima \
    --preprocessing raw roi retinex roi_retinex --hpo 20 --seeds 0 1 2 3 4 \
    --modes within

# Paper-3 deep-tuned CNNs, 10-fold CV + leave-one-dataset-out cross-testing
python run_benchmark.py --models vgg16 resnet50 inception_v3 xception \
    --preprocessing raw roi --modes cv lodo

# Combined hybrid + ablation (individual vs combined feature sources)
python run_benchmark.py --models vit_lora resnet50 hybrid_vit hybrid_resnet50 \
    hybrid_cnn_vit hybrid_cnn_vit_handcrafted --modes within
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from glaucoma_bench.datasets.transforms import PREP_MODES  # noqa: E402
from glaucoma_bench.models.registry import ALL_MODELS  # noqa: E402
from glaucoma_bench.runner import Benchmark  # noqa: E402

ALL_DATASETS = ["rim_one", "drishti_gs", "hygd", "origa", "acrima"]


def parse_args():
    p = argparse.ArgumentParser(
        description="Glaucoma screening benchmark: LoRA/Bayesian-HPO ViT "
                    "(Paper 1 recipe), transfer CNNs (Paper 3) and hybrid "
                    "RF fusion (Paper 2) across 5 public datasets.")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--datasets", nargs="+", default=ALL_DATASETS,
                   help="dataset names or 'all' (5 public datasets)")
    p.add_argument("--models", nargs="+", default=["vit_lora", "resnet50",
                                                   "hybrid_cnn_vit"],
                   help=f"any of {ALL_MODELS}")
    p.add_argument("--preprocessing", nargs="+", default=["raw"],
                   choices=PREP_MODES)
    p.add_argument("--modes", nargs="+", default=["within"],
                   choices=["within", "cv", "lodo"],
                   help="within = 70/10/20 x seeds + zero-shot transfers; "
                        "cv = 10-fold; lodo = leave-one-dataset-out "
                        "cross-testing")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--hpo", type=int, default=0,
                   help="Bayesian HPO trials for vit_lora (>0 enables; "
                        "Paper 1 used 20)")
    p.add_argument("--hpo-epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=None,
                   help="fixed LR (default 1e-4 AdamW for ViT, 1e-4 SGD "
                        "for CNNs per Paper 3)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--tta", type=int, default=4)
    p.add_argument("--kfold", type=int, default=10)
    p.add_argument("--hybrid-epochs", type=int, default=10,
                   help="fine-tuning epochs for hybrid feature backbones")
    p.add_argument("--rf-trees", type=int, default=500)
    p.add_argument("--mrmr-retention", type=float, default=0.2,
                   help="fraction of fused features kept by mRMR "
                        "(Paper 2: 0.2)")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="results")
    p.add_argument("--label-smooth", type=float, default=0.0,
                   help="label smoothing epsilon for training "
                        "(e.g. 0.05; improves calibration)")
    p.add_argument("--no-temperature", action="store_true",
                   help="disable post-hoc temperature scaling (on by "
                        "default; fitted on validation split)")
    p.add_argument("--no-pretrained", action="store_true",
                   help="random init (smoke tests / offline machines)")
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--smoke", action="store_true",
                   help="generate synthetic datasets and run a tiny "
                        "end-to-end verification")
    return p.parse_args()


def main():
    args = parse_args()
    if args.list_models:
        print("models:", *ALL_MODELS, sep="\n  ")
        return
    if args.smoke:
        from scripts.smoke_data import generate_all
        root = os.path.join(os.path.dirname(args.config), "data", "raw")
        generate_all(root)
        args.datasets = ["smoke_a", "smoke_b"]
        args.models = ["vit_lora", "resnet50", "hybrid_cnn_vit"]
        args.preprocessing = ["raw"]
        args.modes = ["within"]
        args.seeds = [0]
        args.epochs = 2
        args.hybrid_epochs = 1
        args.hpo = 0
        args.tta = 1
        args.no_pretrained = True
        args.out = "results_smoke"
        # keep the smoke test light enough for a CPU-only sandbox: tiny ViT,
        # small batches, few workers (the real recipe uses ViT-B/16)
        import glaucoma_bench.models.registry as _reg
        _reg.VIT_ARCH = "vit_tiny_patch16_224"
        args.batch_size = 4
        args.workers = 0          # in-process loading (sandbox RAM limit)
        import torch as _torch
        _torch.set_num_threads(2)
        print("[smoke] synthetic datasets generated; running tiny pipeline")
    if "all" in args.datasets:
        args.datasets = ALL_DATASETS
    unknown = set(args.models) - set(ALL_MODELS)
    if unknown:
        raise SystemExit(f"Unknown models {unknown}; choose from {ALL_MODELS}")
    Benchmark(args).run()


if __name__ == "__main__":
    main()
