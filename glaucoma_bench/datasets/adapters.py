"""Dataset discovery and label harmonisation (Paper 2, Sec. 3.2.5).

All labels are mapped to a common binary formulation: class 0 = normal,
class 1 = glaucoma.  Three layout types are supported (see config.yaml):
folders, csv, filename.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from glob import glob

import pandas as pd
import yaml

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")

# Canonical label mapping across the five datasets.
LABEL_MAP = {
    # textual
    "normal": 0, "healthy": 0, "negative": 0, "n": 0, "gon-": 0, "gon−": 0,
    "no glaucoma": 0, "non-glaucoma": 0,
    "glaucoma": 1, "glaucomatous": 1, "positive": 1, "g": 1, "gon+": 1,
    "suspect": 1, "poag": 1,
    # numeric (ORIGA-style 0/1, HYGD numeric variants)
    "0": 0, "1": 1, "0.0": 0, "1.0": 1,
}


@dataclass
class DatasetSpec:
    name: str
    root: str
    layout: str = "folders"          # folders | csv | filename
    normal_dirs: list = field(default_factory=list)
    glaucoma_dirs: list = field(default_factory=list)
    normal_pattern: str = ""
    glaucoma_pattern: str = ""
    csv: str = ""
    image_col: str = ""
    label_col: str = ""
    image_subdir: str = ""
    masks_dir: str = ""              # optional optic-disc masks (ROI)


def load_specs(config_path: str) -> dict[str, DatasetSpec]:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    specs = {}
    for name, d in cfg["datasets"].items():
        specs[name] = DatasetSpec(name=name, root=d.get("root", ""), **{
            k: v for k, v in d.items() if k != "root"})
    return specs


def _is_img(p: str) -> bool:
    return p.lower().endswith(IMG_EXT)


def _walk_images(root: str) -> list[str]:
    out = []
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if _is_img(fn):
                out.append(os.path.join(dirpath, fn))
    return sorted(out)


def _map_label(raw) -> int:
    key = str(raw).strip().lower()
    if key in LABEL_MAP:
        return LABEL_MAP[key]
    raise ValueError(
        f"Unrecognised label value '{raw}'. Extend LABEL_MAP in adapters.py "
        f"or fix the dataset layout in config.yaml.")


NORMAL_DIR_NAMES = {"normal", "healthy", "negative", "non-glaucoma", "non glaucoma",
                    "normal_healthy", "gon-", "n"}
GLAUCOMA_DIR_NAMES = {"glaucoma", "glaucomatous", "positive", "poag",
                      "suspect", "gon+", "g"}



def _from_folders(spec: DatasetSpec) -> tuple[list[str], list[int]]:
    """Classify every image by its PARENT folder name at any depth, dedupe
    by file name (RIM-ONE r3 duplicates images across two partitions)."""
    paths, labels = [], []
    seen: set[str] = set()
    for dirpath, _, files in os.walk(spec.root):
        parent = os.path.basename(dirpath).strip().lower()
        if parent in NORMAL_DIR_NAMES:
            cls = 0
        elif parent in GLAUCOMA_DIR_NAMES:
            cls = 1
        else:
            continue
        for fn in sorted(files):
            if not _is_img(fn):
                continue
            key = fn.lower()
            if key in seen:
                continue
            seen.add(key)
            paths.append(os.path.join(dirpath, fn))
            labels.append(cls)
    if not paths:
        for cls, dirs in ((0, spec.normal_dirs), (1, spec.glaucoma_dirs)):
            for d in dirs:
                full = os.path.join(spec.root, d)
                if os.path.isdir(full):
                    for p in _walk_images(full):
                        key = os.path.basename(p).lower()
                        if key in seen:
                            continue
                        seen.add(key)
                        paths.append(p)
                        labels.append(cls)
    return paths, labels



def _from_csv(spec: DatasetSpec) -> tuple[list[str], list[int]]:
    csv_path = os.path.join(spec.root, spec.csv)
    if not os.path.isfile(csv_path):
        # Drishti-GS1 ships labels only implicitly (OD/cup GT masks); derive
        # the CSV automatically instead of failing.
        if spec.name == "drishti_gs":
            try:
                from .drishti_masks import derive_labels
                derive_labels(spec.root)
            except Exception as e:
                raise FileNotFoundError(
                    f"{spec.name}: {csv_path} does not exist and automatic "
                    f"label derivation failed: {e}") from e
        else:
            raise FileNotFoundError(
                f"{spec.name}: metadata CSV not found at {csv_path}. "
                f"Download the dataset (see README) or point spec.csv in "
                f"config.yaml at the correct file.")
    df = pd.read_csv(csv_path)
    cols = {c.strip().lower(): c for c in df.columns}

    def resolve(configured: str | None, candidates: list[str], kind: str):
        """Pick the CSV column: explicit config match first (case- and
        space-insensitive), then candidate names, then fuzzy substring
        match.  Returns the ACTUAL column name or None."""
        if configured:
            cfg = configured.strip().lower()
            if cfg in cols:
                return cols[cfg]
        for cand in candidates:
            if cand in cols:
                return cols[cand]
        for cand in candidates:
            for c, actual in cols.items():
                if cand in c:
                    return actual
        return None

    img_col = resolve(spec.image_col,
                      ["image", "image_name", "filename", "file", "img",
                       "name"], "image")
    lbl_col = resolve(spec.label_col,
                      ["label", "glaucoma", "diagnosis", "class", "gon",
                       "status", "target", "disease"], "label")
    if img_col is None or lbl_col is None:
        raise ValueError(
            f"{spec.name}: could not resolve image/label columns in "
            f"{csv_path}.\n  Columns present: {list(df.columns)}\n"
            f"  Set 'image_col' and 'label_col' for this dataset in "
            f"config.yaml to matching names (case-insensitive, substring "
            f"matches work too).")
    base = os.path.join(spec.root, spec.image_subdir) if spec.image_subdir else spec.root
    paths, labels = [], []
    for _, row in df.iterrows():
        fname = str(row[img_col]).strip()
        if not fname or not _is_img(fname):
            continue
        cand = os.path.join(base, os.path.basename(fname))
        if not os.path.isfile(cand):
            hits = glob(os.path.join(base, "**", os.path.basename(fname)),
                        recursive=True)
            if not hits:
                continue  # missing file: skip silently (announced in summary)
            cand = hits[0]
        paths.append(cand)
        labels.append(_map_label(row[lbl_col]))
    return paths, labels


def _from_filename(spec: DatasetSpec) -> tuple[list[str], list[int]]:
    paths, labels = [], []
    for p in _walk_images(spec.root):
        bn = os.path.basename(p)
        if spec.glaucoma_pattern and re.search(spec.glaucoma_pattern, bn):
            labels.append(1)
        elif spec.normal_pattern and re.search(spec.normal_pattern, bn):
            labels.append(0)
        else:
            continue
        paths.append(p)
    return paths, labels


def discover(spec: DatasetSpec, root_override: str | None = None
             ) -> tuple[list[str], list[int]]:
    """Return (image_paths, labels) for one dataset spec."""
    if root_override:
        spec.root = root_override
    if not os.path.isdir(spec.root):
        raise FileNotFoundError(
            f"{spec.name}: dataset root '{spec.root}' does not exist. "
            f"Download it (see README, section 'Datasets') or edit its root "
            f"in config.yaml.")
    dispatch = {"folders": _from_folders, "csv": _from_csv,
                "filename": _from_filename}
    paths, labels = dispatch[spec.layout](spec)


    if not paths:
        raise ValueError(
            f"{spec.name}: no labelled images found under '{spec.root}'. "
            f"Adjust its layout entry in config.yaml (current layout: "
            f"'{spec.layout}').")
    return paths, labels


def dataset_summary(paths: list[str], labels: list[int]) -> str:
    n = sum(1 for l in labels if l == 0)
    g = sum(1 for l in labels if l == 1)
    return f"{len(paths)} images | normal={n} glaucoma={g}"
