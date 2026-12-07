# Reproducing the revision experiments (bioengineering-4734501)

All commands run from the repository root, inside the Python environment
described in `requirements.txt`, on a single 10 GB GPU (RTX 3080 used).

## 1. Fixed-configuration LoRA comparator (comment 8)
Default full-scope configuration (r=8, dropout=0.1, lr=1e-4), no search:
```
python run_benchmark.py --models vit_lora --modes within --seeds 0 1 2 3 4 \
    --preprocessing raw --hpo 0 --out results_fixed_lora
```

## 2. Full fine-tuning comparator (comment 8)
Entire ViT-B/16 backbone (85.8M parameters) unfrozen:
```
python run_benchmark.py --models vit_lora --modes within --seeds 0 1 2 3 4 \
    --preprocessing raw --hpo 0 --full-ft --out results_full_ft
```

## 3. Corrected leave-one-dataset-out (comment 6a)
Hyperparameters selected on the pooled training cohorts only (the affected
protocol selected them on seed-0 partitions of the held-out cohort):
```
python run_benchmark.py --models vit_lora --modes lodo --seeds 0 1 2 3 4 \
    --preprocessing raw --hpo 20 --out results_lodo_fixed
```

## 4. Nested protocol (comment 1b)
Per-seed 20-trial TPE search with checkpoint, threshold and temperature
selection inside each seed's train/val partitions; resumable (completed
per-seed searches are cached and skipped on re-run):
```
python run_benchmark.py --models vit_lora --modes within --seeds 0 1 2 3 4 \
    --preprocessing raw --hpo 20 --nested --out results_nested
```

Datasets: place the five public datasets under `data/raw/` as described in
the README. No images are redistributed by this repository.
