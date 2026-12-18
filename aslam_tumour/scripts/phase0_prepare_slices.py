"""
phase0_prepare_slices.py
Phase 0: turn 3D KiTS23 volumes into the 2D axial slices the pipeline works on.

For every case it:
  1. reads the ground-truth mask (labels only; never an algorithm input)
  2. picks the slices with the largest tumour cross-sections (choose_tumour_slices), or exactly
     the slices listed in --stems-file
  3. saves for each slice:
       slices/<case>_s<idx>_raw.npy   raw scanner values (int16) -> the untouched input for later phases
       slices/<case>_s<idx>_mask.npy  ground-truth labels    -> only for evaluation, never as algorithm input
       slices/<case>_s<idx>.png       normalised 8-bit image -> the "test files" the brief asks us to submit
       previews/<case>_s<idx>.png     image with GT contours, for a quick visual check
  4. writes manifest.csv listing every slice, its label areas and whether it is a training or test slice

Training slices are for choosing parameters. Test slices are only used to report results.

With --stems-file the slice choice in step 2 is skipped: the CSV (columns stem, split) lists exactly
which slices to extract (stem = case_00XXX_sNNN). The main run uses splits/run8_slices.csv. The
slices are still read from the CT volumes, so this is a full Phase 0, not a copy.

The previews also outline the healthy kidney (green) and cysts (cyan) so the tumour can be seen in
context; the manifest records those areas, but no later step uses them.

Usage:
    python -m scripts.phase0_prepare_slices --stems-file splits\\run8_slices.csv
    python -m scripts.phase0_prepare_slices --cases-file <csv with case_num, split> --out <run folder>
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import cv2

from ippr import paths
from ippr.ct_utils import (LABEL_CYST, LABEL_KIDNEY, LABEL_TUMOUR, case_id,
                      normalise_slice)


def choose_tumour_slices(seg, per_case, thickness_mm, pixel_mm, min_tumour_mm2, min_gap_mm=5.0):
    """
    Tumour-target selection (used since 16 Dec 2026, when Aslam's target organ became the tumour).
    The rule reads only the ground-truth labels and was fixed before any segmentation was run:
      1. the case is kept only if its largest tumour cross-section is >= min_tumour_mm2
         (very small tumours, a few millimetres across, are left out of the study set);
      2. slices are ranked by tumour area and the largest are taken, at least min_gap_mm apart
         (so the picks are not near-copies of each other), up to per_case slices;
      3. only slices whose tumour area is >= 50% of the case's largest are eligible.
    Returns [] when the case does not qualify.
    """
    tumour_mm2 = (seg == LABEL_TUMOUR).sum(axis=(1, 2)) * pixel_mm ** 2
    if tumour_mm2.max() < min_tumour_mm2:
        return []
    gap = max(1, int(np.ceil(min_gap_mm / thickness_mm)))
    picks = []
    for idx in np.argsort(-tumour_mm2):
        if tumour_mm2[idx] < 0.5 * tumour_mm2.max():
            break
        if all(abs(int(idx) - q) >= gap for q in picks):
            picks.append(int(idx))
        if len(picks) == per_case:
            break
    return sorted(picks)


def save_preview(img8, mask, path, title):
    """Normalised slice with GT contours: kidney green, tumour red, cyst cyan."""
    plt.figure(figsize=(5, 5))
    plt.imshow(img8, cmap="gray")
    for label, colour in ((LABEL_KIDNEY, "lime"), (LABEL_TUMOUR, "red"), (LABEL_CYST, "cyan")):
        if (mask == label).any():
            plt.contour(mask == label, levels=[0.5], colors=colour, linewidths=0.8)
    plt.title(title, fontsize=9)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(paths.DATASET), help="folder holding case_000XX folders")
    p.add_argument("--first", type=int)
    p.add_argument("--last", type=int)
    p.add_argument("--cases-file", help="CSV with columns case_num, split (train/test)")
    p.add_argument("--per-case", type=int, default=3, help="slices to keep per case")
    p.add_argument("--train-cases", type=int, default=3,
                   help="without --cases-file: the first N cases are training (tuning) cases")
    p.add_argument("--select", choices=["tumour"], default="tumour",
                   help="slice rule: largest tumour cross-sections (choose_tumour_slices)")
    p.add_argument("--min-tumour-mm2", type=float, default=500.0,
                   help="with --select tumour: skip cases whose largest tumour cross-section is smaller")
    p.add_argument("--stems-file", help="CSV with columns stem, split: extract exactly these slices")
    p.add_argument("--out", default=str(paths.OUTPUTS))
    a = p.parse_args()

    out = Path(a.out)
    paths.slices(out).mkdir(parents=True, exist_ok=True)
    paths.previews(out).mkdir(parents=True, exist_ok=True)

    # Which cases, and which split each belongs to. The split is by patient: every slice of a
    # case goes to the same set, so no patient is seen in both training and testing.
    listed = {}                                   # case number -> slice indices (with --stems-file)
    if a.stems_file:
        plan = pd.read_csv(a.stems_file)
        plan["case_num"] = plan.stem.str.slice(5, 10).astype(int)
        plan["idx"] = plan.stem.str.split("_s").str[-1].astype(int)
        if plan.groupby("case_num").split.nunique().max() > 1:
            p.error("a patient appears in both train and test in --stems-file")
        case_split = dict(zip(plan.case_num, plan.split))
        listed = plan.groupby("case_num").idx.apply(sorted).to_dict()
    elif a.cases_file:
        plan = pd.read_csv(a.cases_file)
        case_split = dict(zip(plan.case_num.astype(int), plan.split))
    elif a.first is not None and a.last is not None:
        nums = range(a.first, a.last + 1)
        case_split = {n: ("train" if i < a.train_cases else "test") for i, n in enumerate(nums)}
    else:
        p.error("give --stems-file, --cases-file, or --first and --last")

    rows = []
    for n, split in case_split.items():
        cid = case_id(n)
        folder = Path(a.data) / cid
        if not (folder / "imaging.nii.gz").exists():
            print(f"{cid}: imaging.nii.gz missing, skipped (run download_cases.py first)")
            continue

        seg_nii = nib.load(str(folder / "segmentation.nii.gz"))
        img_nii = nib.load(str(folder / "imaging.nii.gz"))
        seg = np.asarray(seg_nii.dataobj).astype(np.uint8)
        spacing = [float(s) for s in img_nii.header.get_zooms()]

        if listed:
            picks = listed[n]
        else:
            picks = choose_tumour_slices(seg, a.per_case, spacing[0], spacing[1], a.min_tumour_mm2)
            if not picks:
                print(f"{cid}: largest tumour below {a.min_tumour_mm2:g} mm2, case left out")
                continue
        for idx in picks:
            raw = np.asarray(img_nii.dataobj[idx], dtype=np.float32)  # reads one slice only
            mask = seg[idx]
            stem = f"{cid}_s{idx:03d}"
            np.save(paths.slices(out) / f"{stem}_raw.npy", raw.astype(np.int16))
            np.save(paths.slices(out) / f"{stem}_mask.npy", mask)
            img8 = normalise_slice(raw)   # percentile clip of the body, no HU values
            cv2.imwrite(str(paths.slices(out) / f"{stem}.png"), img8)
            save_preview(img8, mask, paths.previews(out) / f"{stem}.png", f"{stem} ({split})")
            rows.append({
                "stem": stem, "case": cid, "slice": idx, "split": split,
                "slice_thickness_mm": spacing[0], "pixel_mm": spacing[1],
                "kidney_px": int((mask >= LABEL_KIDNEY).sum()),
                "tumour_px": int((mask == LABEL_TUMOUR).sum()),
                "cyst_px": int((mask == LABEL_CYST).sum()),
                "raw_min": float(raw.min()), "raw_max": float(raw.max()),
            })
        print(f"{cid}: {seg.shape[0]} slices, kept {picks} ({split})")

    df = pd.DataFrame(rows)
    df.to_csv(paths.manifest(out), index=False)
    if len(df):
        print(f"\n{len(df)} slices saved to {out.resolve()}")
        print(df.groupby("split").size().to_string())


if __name__ == "__main__":
    main()
