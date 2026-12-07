# Glaucoma-Bayesian-Optimised-lora-benchmark


Companion code for *Bayesian-Optimised Low-Rank Adaptation of Vision
Transformers for Glaucoma Classification* (Bioengineering, manuscript
bioengineering-4734501).

Evaluates a LoRA-adapted ViT-B/16 with 20-trial TPE Bayesian hyperparameter
optimisation across five public glaucoma fundus datasets (2,688 images):
RIM-ONE, DRISHTI-GS, HYGD, ORIGA and ACRIMA — within-dataset (70/10/20,
five seeds), zero-shot cross-dataset transfer, pooled 10-fold
cross-validation and leave-one-dataset-out protocols.

## Setup
```
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Data
Place each public dataset under `data/raw/<name>` following the layout in
`config.yaml` (sources and download instructions: RIM-ONE r3, DRISHTI-GS1
from CVIT IIIT-Hyderabad, HYGD from PhysioNet, ORIGA, ACRIMA). Labels are
harmonised to 0 = normal, 1 = glaucoma (`glaucoma_bench/datasets/adapters.py`).

## Run
```
# main recipe: within + transfers, 20-trial Bayesian HPO per dataset
python run_benchmark.py --models vit_lora --modes within --seeds 0 1 2 3 4 \
    --preprocessing raw --hpo 20 --out results

# revision experiments: see REPRODUCING.md
```

## Structure
- `run_benchmark.py` — CLI entry point
- `glaucoma_bench/runner.py` — experiment orchestration (within / cv / lodo)
- `glaucoma_bench/datasets/splits.py` — stratified 70/10/20 splits, 10-fold, validation carve-outs
- `glaucoma_bench/training/hpo.py` — TPE Bayesian search (rank, dropout, lr)
- `glaucoma_bench/training/engine.py` — weighted BCE, balanced sampling, best-val-F1 checkpoints, TTA, MCC threshold
- `glaucoma_bench/models/lora.py` — LoRA on all attention and MLP projections

## Reference
If you use this code, please cite:
```
@article{alhasson2026bayesian,
  title   = {Bayesian-Optimised Low-Rank Adaptation of Vision Transformers
             for Glaucoma Classification},
  author  = {Alhasson, Haifa F. and Alharbi, Shuaa S. and Alluwimi, Muhammed S.},
  journal = {Bioengineering},
  year    = {2026},
  note    = {Manuscript bioengineering-4734501, in revision}
}

