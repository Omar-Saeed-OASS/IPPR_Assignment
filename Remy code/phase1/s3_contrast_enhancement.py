"""
Phase 1 - Section 3: Contrast Enhancement - Histogram Equalisation vs CLAHE
===========================================================================

Applied to the normalised 8-bit slice after spatial filtering (the chosen Section 2 output),
so that noise is reduced before contrast is stretched.

  Histogram Equalisation (HE, global, no parameters)
      s_k = (L - 1) * sum_{j=0..k} n_j / N  = (L - 1) * CDF(r_k)
      One mapping for the whole image, flattening the global histogram.

  CLAHE (Contrast Limited Adaptive Histogram Equalisation)
      The image is divided into tile x tile regions; each region's histogram is clipped at the clip
      limit (excess redistributed), equalised, and neighbouring regions are blended bilinearly.
      clip limit -> how strongly contrast (and noise) may be amplified
      tile grid  -> how local the enhancement is

Input  : s2_spatial_filtering/images/<case>_<CHOSEN>.png   (set INPUT = "normalized" to use the S1 image)
Outputs (phase1_output/<split>/s3_contrast_enhancement/)
    images/<case>_<variant>.png
    figures/<case>_contrast.png        row 1: input vs HE, row 2: CLAHE clip limits, row 3: CLAHE tile sizes
    figures/<case>_he_histogram.png    image and histogram before and after Histogram Equalisation
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from common import S1, S2, S3, read_image, save_grid, save_image, setup_section
from s2_spatial_filtering import CHOSEN as SPATIAL_CHOSEN

INPUT = SPATIAL_CHOSEN          # or "normalized"

CLIP_LIMITS = (1.0, 2.0, 4.0)   # compared at TILE_FIXED
TILE_SIZES = (4, 8, 16)         # compared at CLIP_FIXED
CLIP_FIXED, TILE_FIXED = 2.0, 8


def clahe(img, clip, tile):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(img)


def variant_name(clip, tile):
    return f"clahe_clip{clip:g}_tile{tile}"


# All variants evaluated in Section 5: (variant name, function)
VARIANTS = [("he", cv2.equalizeHist)] + [
    (variant_name(c, t), lambda img, c=c, t=t: clahe(img, c, t))
    for c, t in dict.fromkeys([(c, TILE_FIXED) for c in CLIP_LIMITS] + [(CLIP_FIXED, t) for t in TILE_SIZES])]


def save_he_histogram(path, case, before, after):
    """Image and grey-level histogram h(r_k) = n_k before and after Histogram Equalisation.
    Pixels outside the body (grey level 0 in the input, ~50% of the slice) are left out of both
    histograms, otherwise that single bar hides the distribution of the tissue."""
    body = before > 0
    fig, ax = plt.subplots(2, 2, figsize=(13, 10), gridspec_kw={"width_ratios": [1, 1.4]})
    for row, (img, label) in enumerate(((before, "Before HE (input)"), (after, "After HE"))):
        ax[row, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
        ax[row, 0].set_title(label, fontsize=11)
        ax[row, 0].axis("off")
        counts = np.bincount(img[body], minlength=256)
        ax[row, 1].bar(np.arange(256), counts, width=1.0, color="#2a78d6")
        ax[row, 1].set_xlim(-1, 256)
        ax[row, 1].set_title(f"Histogram - {label} (body pixels only)", fontsize=11)
        ax[row, 1].set_xlabel("Grey level r_k")
        ax[row, 1].set_ylabel("Number of pixels n_k")
        ax[row, 1].spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{case} - Histogram Equalisation: before and after", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    sec = setup_section(S3, __doc__)
    for s in tqdm(sec.slices, desc="Section 3"):
        src = read_image(sec.split, S1, s.case, "normalized") if INPUT == "normalized" \
            else read_image(sec.split, S2, s.case, INPUT)
        out = {name: fn(src) for name, fn in VARIANTS}
        for name, img in out.items():
            save_image(sec, s.case, name, img)

        grid = [
            [(src, f"Input ({INPUT})"), (out["he"], "Histogram Equalisation")],
            [(out[variant_name(c, TILE_FIXED)], f"CLAHE clip={c:g}, tile={TILE_FIXED}x{TILE_FIXED}") for c in CLIP_LIMITS],
            [(out[variant_name(CLIP_FIXED, t)], f"CLAHE clip={CLIP_FIXED:g}, tile={t}x{t}") for t in TILE_SIZES],
        ]
        save_grid(sec.figures_dir / f"{s.case}_contrast.png", f"{s.case} - HE vs CLAHE", grid)
        save_he_histogram(sec.figures_dir / f"{s.case}_he_histogram.png", s.case, src, out["he"])
    print(f"Outputs: {sec.out_dir}")


if __name__ == "__main__":
    main()
