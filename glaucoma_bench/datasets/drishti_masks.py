"""Auto-labelling for Drishti-GS1 from its optic-disc/cup GT masks.

Moved from scripts/ into the package so the benchmark can regenerate
labels.csv automatically when it is missing.  Kaggle mirror: masks live in
'GT' folders; official release: 'Annotations'.  Glaucoma when the vertical
cup-to-disc ratio (VCDR) >= 0.6 (clinical convention).
"""
from __future__ import annotations

import csv
import os

import cv2
import numpy as np

CDR_THRESHOLD = 0.6


def find_image_dirs(root: str) -> list[str]:
    return sorted(
        dp for dp, dn, _ in os.walk(root)
        if os.path.basename(dp).lower() == "images")


def find_mask_dirs(root: str) -> list[str]:
    out = []
    for dp, dn, _ in os.walk(root):
        base = os.path.basename(dp).lower()
        if base.startswith("annotation") or base in ("gt", "groundtruth",
                                                     "ground_truth"):
            out.append(dp)
    return sorted(out)


def load_mask(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise IOError(f"cannot read mask {path}")
    return (m > 127).astype(np.uint8)


def mask_extent(mask: np.ndarray):
    num, lab, stats, cent = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8))
    if num <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (cent[i][0], cent[i][1], float(stats[i, cv2.CC_STAT_HEIGHT]),
            float(stats[i, cv2.CC_STAT_AREA]))


def vcdr_for(image_path: str, ann_files: dict[str, list[str]]) -> float | None:
    """VCDR from the image's OD + cup soft maps (majority-vote masks).

    `ann_files` maps *image id* (lower-cased, e.g. 'drishti_gs_002') to the
    list of mask files belonging to it — flattened from per-image GT
    subfolders as well as flat annotation folders."""
    iid = os.path.splitext(os.path.basename(image_path))[0].lower()

    def _matches(fname: str) -> bool:
        # match both 'drishtiGS_002' and 'drishti_gs_002'-style ids
        fn = os.path.basename(fname).lower()
        return (iid in fn) or (iid.replace("_", "") in fn.replace("_", ""))

    def find(kind: str) -> list[str]:
        hits = []
        for key, files in ann_files.items():
            if not _matches(key):
                continue
            for f in files:
                ln = os.path.basename(f).lower()
                if kind == "cup" and "cup" in ln:
                    hits.append(f)
                elif kind == "od" and ("od" in ln or "disc" in ln
                                       or "rim" in ln):
                    hits.append(f)
        return hits

    def best(hits: list[str]):
        if not hits:
            return None
        masks = []
        for h in hits[:6]:
            try:
                masks.append(load_mask(h))
            except Exception:
                pass
        if not masks:
            return None
        return (np.mean(masks, axis=0) > 0.5).astype(np.uint8)

    od, cup = best(find("od")), best(find("cup"))
    if od is None or cup is None:
        # fallback: two masks in the image's annotation set by vertical
        # extent (larger = disc, smaller = cup)
        cand = [f for files in ann_files.values() for f in files
                if _matches(os.path.basename(f))]
        exts = []
        for f in cand:
            try:
                e = mask_extent(load_mask(f))
                if e:
                    exts.append((e[2], e[3], f))
            except Exception:
                continue
        if len(exts) < 2:
            return None
        exts.sort(reverse=True)
        od, cup = load_mask(exts[0][2]), load_mask(exts[1][2])

    e_od, e_cup = mask_extent(od), mask_extent(cup)
    if not e_od or not e_cup:
        return None
    return e_cup[2] / max(e_od[2], 1.0)


def derive_labels(root: str, cdr_threshold: float = CDR_THRESHOLD,
                  verbose: bool = False) -> int:
    """Write <root>/labels.csv from GT masks.  Returns the number of images
    labelled.  Raises RuntimeError with a clear message when masks/images
    are missing or unusable."""
    img_dirs = find_image_dirs(root)
    mask_dirs = find_mask_dirs(root)
    if not img_dirs:
        raise RuntimeError(f"No 'Images' folders under {root}")
    if not mask_dirs:
        raise RuntimeError(
            f"No mask folders ('GT' or 'Annotations') under {root}. "
            f"The Drishti-GS release with masks is required to derive "
            f"labels automatically.")

    ann_files: dict[str, list[str]] = {}
    for d in mask_dirs:
        for dp, _, files in os.walk(d):
            for f in files:
                if f.lower().endswith((".png", ".jpg", ".tif", ".bmp")):
                    # key = the image-id stem of the mask file, with the
                    # mask-type suffix stripped; handles both flat layouts
                    # (drishtiGS_012_ODbg.png) and per-image subfolders
                    # (GT/drishtiGS_012/<anything>.png)
                    stem = os.path.splitext(f)[0].lower()
                    for suf in ("_odbg", "_cupbg", "_od", "_cup"):
                        if stem.endswith(suf):
                            stem = stem[: -len(suf)]
                            break
                    ann_files.setdefault(stem, []).append(os.path.join(dp, f))
    print(f"[drishti_gs] {sum(len(v) for v in ann_files.values())} mask "
          f"files indexed under {len(ann_files)} image ids")

    rows = []
    for d in img_dirs:
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            p = os.path.join(d, f)
            v = vcdr_for(p, ann_files)
            rows.append((f, v))
            if verbose:
                print(f"  {f}: VCDR={'n/a' if v is None else f'{v:.3f}'}")
    n_ok = sum(1 for _, v in rows if v is not None)
    if n_ok == 0 and ann_files:
        # first unmatched image vs available mask ids — shows the mismatch
        first_img = rows[0][0] if rows else "?"
        sample_ids = list(ann_files)[:6]
        raise RuntimeError(
            f"VCDR could not be computed for any of {len(rows)} images. "
            f"Example image '{first_img}' did not match any indexed mask id. "
            f"Sample mask ids: {sample_ids}. Rename the GT files/folders "
            f"accordingly or report this message.")

    labelled = [(f, int(v >= cdr_threshold)) for f, v in rows
                if v is not None]
    if not labelled:
        raise RuntimeError(
            "Could not compute VCDR for any image — check that mask files "
            "(e.g. drishtiGS_012_ODbg.png / drishtiGS_012_cupbg.png) exist "
            "in the GT folders.")

    out_csv = os.path.join(root, "labels.csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "label"])
        w.writerows(labelled)
    n_g = sum(l for _, l in labelled)
    print(f"[drishti_gs] auto-labelled {len(labelled)} images "
          f"(glaucoma={n_g}, normal={len(labelled) - n_g}, "
          f"VCDR threshold {cdr_threshold}) -> {out_csv}")
    return len(labelled)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/Drishti-GS")
    ap.add_argument("--cdr", type=float, default=CDR_THRESHOLD)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    derive_labels(a.root, a.cdr, verbose=not a.quiet)
