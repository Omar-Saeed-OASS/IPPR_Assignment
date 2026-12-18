"""
Phase 1 - Section 2: Spatial Domain Filtering - Bilateral vs Median vs Mean
===========================================================================

All three filters operate directly on the pixels of the 8-bit normalized slice, g(x,y) = T[f(x,y)],
using a window that slides over the image. Each filter is shown with three parameter settings.

  Bilateral (edge-preserving)
      g(p) = 1/W_p * sum_q f(q) * exp(-|p-q|^2 / 2 sigma_s^2) * exp(-(f(p)-f(q))^2 / 2 sigma_r^2)
      Pixels across an intensity edge get almost no weight, so noise is smoothed but edges stay sharp.
      d = neighbourhood diameter, sigma_r (sigmaColor) = intensity range, sigma_s (sigmaSpace) = spatial range.

  Median (standard)
      g(x,y) = median of the k x k neighbourhood. Non-linear; removes impulse noise / streaks.

  Mean / box averaging (additional comparison, from the lecture on smoothing spatial filters)
      g(x,y) = 1/k^2 * sum of the k x k neighbourhood. Linear; smooths noise and edges equally.

Input  : s1_normalization/images/<case>_normalized.png
Outputs (phase1_output/<split>/s2_spatial_filtering/)
    images/<case>_<variant>.png   every filter/parameter output
    figures/<case>_spatial.png        full slice, rows = filter, columns = parameter setting
"""

import cv2
from tqdm import tqdm

from common import S1, S2, read_image, save_grid, save_image, setup_section

# Parameter settings compared side by side: (variant name, caption, function)
VARIANTS = {
    "bilateral": [
        (f"bilateral_d9_sr{sr}_ss5", f"Bilateral d=9, σr={sr}, σs=5",
         lambda img, sr=sr: cv2.bilateralFilter(img, 9, sr, 5)) for sr in (10, 30, 60)],
    "median": [
        (f"median_k{k}", f"Median {k}x{k}", lambda img, k=k: cv2.medianBlur(img, k)) for k in (3, 5, 7)],
    "mean": [
        (f"mean_k{k}", f"Mean {k}x{k}", lambda img, k=k: cv2.blur(img, (k, k))) for k in (3, 5, 7)],
}

# Setting passed on to Section 3 and to Phase 2. Change after reviewing the figures and Section 5.
CHOSEN = "bilateral_d9_sr30_ss5"


def main():
    sec = setup_section(S2, __doc__)
    for s in tqdm(sec.slices, desc="Section 2"):
        normalized = read_image(sec.split, S1, s.case, "normalized")
        grid = []
        for family, variants in VARIANTS.items():
            row = [(normalized, "Normalised input")]
            for name, caption, fn in variants:
                out = fn(normalized)
                save_image(sec, s.case, name, out)
                row.append((out, caption))
            grid.append(row)
        save_grid(sec.figures_dir / f"{s.case}_spatial.png",
                  f"{s.case} - spatial filtering (rows: Bilateral / Median / Mean)", grid)
    print(f"Outputs: {sec.out_dir}")


if __name__ == "__main__":
    main()
