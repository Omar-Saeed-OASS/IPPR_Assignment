"""
Shared helpers for Phase 1 (kidney tumor slices): configuration, loading, image I/O, figures, metrics.

Run the sections in order from the project folder (each one reads the previous section's images):
    python phase1/s1_normalization.py          1. Intensity normalisation: min-max vs percentile stretch (8-bit)
    python phase1/s2_spatial_filtering.py      2. Spatial filtering: Bilateral vs Median vs Mean
    python phase1/s3_contrast_enhancement.py   3. Contrast enhancement: HE vs CLAHE
    python phase1/s4_frequency_domain.py       4. Frequency domain: 2D-DFT + Ideal LPF + Gaussian HPF
    python phase1/s5_validation.py             5. Validation: PSNR & CNR
or all at once:  python phase1/run_phase1.py   (add --split test --cases 440-449 for test images)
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
INPUT_DIR = ROOT / "extracted_2d_slices_new"          # produced by reading.py
OUTPUT_ROOT = ROOT / "phase1_output"
DEFAULT_CASES = {"train": "400-439", "test": "440-449"}   # KiTS23 has no cases 300-399

S1, S2, S3, S4, S5 = ("s1_normalization", "s2_spatial_filtering", "s3_contrast_enhancement",
                      "s4_frequency_domain", "s5_validation")

TUMOR_LABEL = 2            # KiTS23 labels: 1 = kidney, 2 = tumor, 3 = cyst


# ---------------------------------------------------------------------------
# Setup & loading
# ---------------------------------------------------------------------------
@dataclass
class Slice:
    case: str
    raw: np.ndarray      # raw slice image (16-bit PNG from reading.py, no Hounsfield Units)
    mask: np.ndarray     # ground-truth labels (used only for the CNR regions in Section 5)


@dataclass
class Section:
    split: str
    cases: tuple
    out_dir: Path
    images_dir: Path
    figures_dir: Path
    slices: list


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

    slices = load_tumor_slices(start, end)
    print(f"[{name} | {args.split}] cases {start}-{end}: {len(slices)} tumor slices")
    if not slices:
        raise SystemExit("No tumor slices found - run download_cases.py and reading.py for these cases first.")
    return Section(args.split, (start, end), out_dir, images_dir, figures_dir, slices)


def load_tumor_slices(case_start, case_end):
    """One slice per case: the slice with the largest tumor area (from reading.py). Older extractions did
    not write a separate tumor file when that slice was also the largest-kidney slice -> use the kidney file."""
    slices = []
    for num in range(case_start, case_end + 1):
        case = f"case_{num:05d}"
        for kind in ("tumor", "kidney"):
            raw_path = INPUT_DIR / "images_png" / f"{case}_{kind}_img.png"
            mask_path = INPUT_DIR / "masks_png" / f"{case}_{kind}_mask.png"
            if raw_path.exists() and mask_path.exists():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
                if (mask == TUMOR_LABEL).any():
                    slices.append(Slice(case, cv2.imread(str(raw_path), cv2.IMREAD_UNCHANGED), mask))
                    break
    return slices


def save_image(sec, case, name, img):
    cv2.imwrite(str(sec.images_dir / f"{case}_{name}.png"), img)


def read_image(split, section, case, name):
    """Read an 8-bit image written by an earlier section."""
    path = OUTPUT_ROOT / split / section / "images" / f"{case}_{name}.png"
    if not path.exists():
        raise SystemExit(f"Missing {path}\nRun {section}.py --split {split} first.")
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def save_grid(path, title, grid):
    """grid: list of rows, each row a list of (image, caption) or None for an empty cell.
    8-bit images are displayed with a fixed 0-255 range so brightness differences stay visible."""
    nrows, ncols = len(grid), max(len(r) for r in grid)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 4.3 * nrows), squeeze=False)
    for r, row in enumerate(grid):
        for c in range(ncols):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(row) and row[c] is not None:
                img, caption = row[c]
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
                ax.set_title(caption, fontsize=10)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Metrics (used by Section 5)
# ---------------------------------------------------------------------------
RING_INNER, RING_OUTER = 3, 15   # surrounding-background ring around the tumor (pixels)


def tumor_and_background(mask):
    """Soft tissue of interest = tumor; surrounding background = unlabelled tissue in a ring
    RING_INNER..RING_OUTER pixels around the tumor."""
    tumor = (mask == TUMOR_LABEL).astype(np.uint8)
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ring = cv2.dilate(tumor, k(RING_OUTER)).astype(bool) & ~cv2.dilate(tumor, k(RING_INNER)).astype(bool)
    return tumor.astype(bool), ring & (mask == 0)


def psnr(reference, test):
    """PSNR = 10 log10(255^2 / MSE)."""
    mse = np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def cnr(img, tissue, background):
    """CNR = |mean_tissue - mean_background| / std_background."""
    t, b = img[tissue].astype(np.float64), img[background].astype(np.float64)
    return float("nan") if b.std() == 0 else float(abs(t.mean() - b.mean()) / b.std())
