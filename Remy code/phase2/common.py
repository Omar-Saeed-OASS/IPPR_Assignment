"""
Shared helpers for Phase 2 (kidney tumor segmentation): configuration, loading, ROI, metrics, overlays.

Run the sections in order from the project folder (Phase 1 must have been run first):
    python phase2/s1_morphology.py      1. Custom structuring elements: erosion, dilation, opening, closing
    python phase2/s2_segmentation.py    2. Segmentation: A Multi-Otsu, B marker-controlled watershed
                                           (every parameter setting)
    python phase2/s3_validation.py      3. Mask validation: Dice, IoU (tune on 70%, report on held-out 30%)
or all at once:  python phase2/run_phase2.py

Input of Phase 2 = the Phase 1 output selected by Phase 1 Section 5 (final_enhanced/<case>_enhanced.png).

Semi-automatic protocol (region of interest)
--------------------------------------------
Every strategy segments the tumor inside a rectangular region of interest (ROI) and starts from the ROI's
spatial centroid (seed). In clinical CAD tools the ROI is drawn by the radiologist; for the experiments it
is simulated from the reference annotation: the bounding box of the dominant tumor lesion, enlarged by
ROI_PAD (25 %) of its size on every side, so it is a loose box, not the tumor outline. Section 3 also tests
how sensitive the result is to a badly placed box (random shift / scale of the ROI).
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # figures are saved to files, no GUI window
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
MASK_DIR = ROOT / "extracted_2d_slices_new" / "masks_png"           # ground truth (reading.py)
PHASE1_ROOT = ROOT / "phase1_output"                                 # enhanced slices (Phase 1)
OUTPUT_ROOT = ROOT / "phase2_output"
DEFAULT_CASES = {"train": "400-439", "test": "440-449"}

S1, S2, S3 = "s1_morphology", "s2_segmentation", "s3_validation"

TUMOR_LABEL = 2            # KiTS23 labels: 1 = kidney, 2 = tumor, 3 = cyst
ROI_PAD = 0.25             # ROI = lesion bounding box enlarged by 25 % of its height / width per side
TUNE_FRACTION = 0.7        # 70 % of cases to choose parameters, 30 % held out to report results
SPLIT_SEED = 42
DICE_TARGET = 0.75


# ---------------------------------------------------------------------------
# Setup & loading
# ---------------------------------------------------------------------------
@dataclass
class Case:
    case: str
    image: np.ndarray       # 8-bit enhanced slice from Phase 1
    gt_all: np.ndarray      # every tumor pixel of the slice (label 2)
    gt: np.ndarray          # dominant tumor lesion = the lesion the ROI encloses (evaluation target)
    roi: tuple              # (y0, y1, x0, x1), end-exclusive
    subset: str             # "tune" or "test"


@dataclass
class Section:
    split: str
    cases: tuple
    out_dir: Path
    images_dir: Path
    figures_dir: Path
    data: list


def setup_section(name, description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--cases", help="inclusive case range, e.g. 400-439")
    args = ap.parse_args()
    start, end = (int(x) for x in (args.cases or DEFAULT_CASES[args.split]).split("-"))

    out_dir = OUTPUT_ROOT / args.split / name
    images_dir, figures_dir = out_dir / "images", out_dir / "figures"
    images_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    data = load_cases(args.split, start, end)
    n_tune = sum(c.subset == "tune" for c in data)
    print(f"[{name} | {args.split}] cases {start}-{end}: {len(data)} slices "
          f"({n_tune} tune / {len(data) - n_tune} held-out test)")
    if not data:
        raise SystemExit("No enhanced slices found - run Phase 1 (phase1/run_phase1.py) for these cases first.")
    return Section(args.split, (start, end), out_dir, images_dir, figures_dir, data)


def load_cases(split, case_start, case_end):
    enhanced_dir = PHASE1_ROOT / split / "s5_validation" / "final_enhanced"
    data = []
    for num in range(case_start, case_end + 1):
        case = f"case_{num:05d}"
        img_path, mask_path = enhanced_dir / f"{case}_enhanced.png", MASK_DIR / f"{case}_tumor_mask.png"
        if not (img_path.exists() and mask_path.exists()):
            continue
        gt_all = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED) == TUMOR_LABEL
        if not gt_all.any():
            continue
        gt = largest_component(gt_all)
        data.append(Case(case, cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE), gt_all, gt,
                         simulate_roi(gt), ""))
    # Reproducible random 70 / 30 split of the cases
    order = np.random.default_rng(SPLIT_SEED).permutation(len(data))
    n_tune = int(round(TUNE_FRACTION * len(data)))
    for rank, idx in enumerate(order):
        data[idx].subset = "tune" if rank < n_tune else "test"
    return data


def largest_component(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(mask.shape, bool)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


# ---------------------------------------------------------------------------
# Region of interest
# ---------------------------------------------------------------------------
def simulate_roi(lesion, pad=ROI_PAD, shift=(0.0, 0.0), scale=1.0):
    """Loose box around the lesion: bounding box enlarged by `pad` of its size on each side.
    shift (dy, dx, as a fraction of the box size) and scale are used by the robustness test."""
    ys, xs = np.where(lesion)
    h, w = lesion.shape
    bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    cy, cx = (ys.min() + ys.max()) / 2 + shift[0] * bh, (xs.min() + xs.max()) / 2 + shift[1] * bw
    half_h, half_w = scale * (bh / 2 + pad * bh + 3), scale * (bw / 2 + pad * bw + 3)
    y0, y1 = int(max(0, round(cy - half_h))), int(min(h, round(cy + half_h) + 1))
    x0, x1 = int(max(0, round(cx - half_w))), int(min(w, round(cx + half_w) + 1))
    return y0, y1, x0, x1


def roi_centre(roi):
    """Spatial centroid of the ROI = seed point of every strategy."""
    y0, y1, x0, x1 = roi
    return (y0 + y1 - 1) // 2, (x0 + x1 - 1) // 2


def seed_radius(roi):
    y0, y1, x0, x1 = roi
    return max(2, min(y1 - y0, x1 - x0) // 8)


# ---------------------------------------------------------------------------
# Mask I/O
# ---------------------------------------------------------------------------
def save_mask(sec, case, name, mask):
    cv2.imwrite(str(sec.images_dir / f"{case}_{name}.png"), mask.astype(np.uint8) * 255)


def read_mask(split, section, case, name):
    path = OUTPUT_ROOT / split / section / "images" / f"{case}_{name}.png"
    if not path.exists():
        raise SystemExit(f"Missing {path}\nRun {section}.py --split {split} first.")
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 0


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def mask_metrics(pred, gt, roi=None):
    """Overlap metrics between the predicted mask A and the ground truth B.
        Dice = 2|A∩B| / (|A| + |B|)          IoU (Jaccard) = |A∩B| / |A∪B|
        Precision = |A∩B| / |A|              Recall (sensitivity) = |A∩B| / |B|
        Pixel accuracy = (TP + TN) / N, computed inside the ROI (over the whole 512x512 slice it is
        always > 99 % because the tumor is a tiny fraction of the image)."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp, fn = np.logical_and(pred, ~gt).sum(), np.logical_and(~pred, gt).sum()
    if roi is not None:
        y0, y1, x0, x1 = roi
        p, g = pred[y0:y1, x0:x1], gt[y0:y1, x0:x1]
        acc = float((p == g).mean())
    else:
        acc = float((pred == gt).mean())
    return {"dice": 2 * tp / max(2 * tp + fp + fn, 1), "iou": tp / max(tp + fp + fn, 1),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "accuracy_roi": acc}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
RED, GREEN = (0, 0, 255), (0, 255, 0)   # BGR


def overlay(img, pred=None, gt=None, thickness=1):
    """Original slice with the predicted mask (red contour) and ground truth (green contour)."""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for mask, colour in ((gt, GREEN), (pred, RED)):
        if mask is not None and mask.any():
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, contours, -1, colour, thickness, cv2.LINE_AA)
    return out


def save_panels(path, title, panels, ncols=None):
    """panels: list of (image, caption); BGR images are converted for display, 2-D shown in grey."""
    ncols = ncols or len(panels)
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.6 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (img, caption) in zip(axes.ravel(), panels):
        if img.ndim == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255 if img.dtype == np.uint8 else 1)
        ax.set_title(caption, fontsize=10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=90)
    plt.close(fig)
