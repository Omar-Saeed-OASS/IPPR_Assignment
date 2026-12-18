"""
Phase 2 - Section 2: Tumor Segmentation - Multi-Otsu vs Marker-Controlled Watershed
===================================================================================

Both strategies work on the Phase 1 output inside the region of interest (ROI, see common.py) and start
from its spatial centroid (seed). Before thresholding, a 7x7 median filter evens out the heterogeneous
tumor texture (necrotic / enhancing parts); every raw mask is then refined with the morphological
pipeline of Section 1 (opening, seed component, closing, hole filling, convex hull).

  Strategy A - Multi-Otsu thresholding (parameter: number of classes K)
      K-1 thresholds t_1 < ... < t_{K-1} chosen inside the ROI to maximise the between-class variance
          sigma_B^2 = sum_k w_k (mu_k - mu_T)^2
      The tumor = the class that occupies most of the seed disk.

  Strategy B - Marker-controlled watershed (parameter: intensity tolerance T)
      Relief       : morphological gradient of the Gaussian-smoothed slice, g = (f ⊕ B) - (f ⊖ B)
      Markers      : tumor  = disk at the seed;
                     background = everything outside the ROI + ROI pixels whose median-filtered grey level
                     differs from the seed median by more than T
      The relief is flooded from the markers; the basins reached by the tumor marker form the tumor, and
      the two floods meet on the ridge of the gradient = the strongest edge between tumor and surroundings.
      Markers prevent the over-segmentation of the plain watershed transform.

Outputs (phase2_output/<split>/s2_segmentation/)
    images/<case>_<variant>.png       refined binary mask (0 / 255) of every strategy and parameter
    figures/<case>_segmentation.png   default setting of each strategy: raw and refined mask
"""

import cv2
import numpy as np
from skimage.filters import threshold_multiotsu
from skimage.segmentation import watershed
from tqdm import tqdm

from s1_morphology import disk_se, refine_mask

MEDIAN_K = 7

# Parameter settings compared (Section 3 selects the best one per strategy on the tuning cases)
STRATEGIES = {
    "A_multiotsu": {"label": "A: Multi-Otsu", "param": "classes", "values": (2, 3, 4), "default": 3},
    "B_watershed": {"label": "B: Marker-controlled watershed", "param": "T", "values": (25, 35, 50, 65),
                    "default": 50},
}


def variant_name(strategy, value):
    return f"{strategy}_{STRATEGIES[strategy]['param']}{value:g}"


def _seed(roi):
    from common import roi_centre, seed_radius
    return roi_centre(roi), seed_radius(roi)


def _seed_disk(shape, seed, r):
    m = np.zeros(shape, np.uint8)
    cv2.circle(m, (int(seed[1]), int(seed[0])), r, 1, -1)
    return m.astype(bool)


# ---------------------------------------------------------------------------
# Strategy A: Multi-Otsu thresholding
# ---------------------------------------------------------------------------
def multi_otsu_raw(img, roi, classes=3):
    y0, y1, x0, x1 = roi
    (sy, sx), r = _seed(roi)
    f = cv2.medianBlur(img, MEDIAN_K)[y0:y1, x0:x1]
    try:
        thresholds = threshold_multiotsu(f, classes=classes)
    except ValueError:                       # too few distinct grey levels in a tiny ROI
        thresholds = threshold_multiotsu(f, classes=2)
    regions = np.digitize(f, thresholds)
    disk = _seed_disk(f.shape, (sy - y0, sx - x0), r)
    tumor_class = np.bincount(regions[disk]).argmax()
    raw = np.zeros(img.shape, bool)
    raw[y0:y1, x0:x1] = regions == tumor_class
    return raw


# ---------------------------------------------------------------------------
# Strategy B: Marker-controlled watershed
# ---------------------------------------------------------------------------
def watershed_raw(img, roi, T=50):
    y0, y1, x0, x1 = roi
    seed, r = _seed(roi)
    f = cv2.medianBlur(img, MEDIAN_K).astype(np.float64)
    seed_level = np.median(f[_seed_disk(img.shape, seed, r)])
    relief = cv2.morphologyEx(cv2.GaussianBlur(img, (5, 5), 0), cv2.MORPH_GRADIENT, disk_se(1))

    markers = np.ones(img.shape, np.int32)               # 1 = background marker
    inner = np.zeros(img.shape, bool)
    inner[y0 + 1:y1 - 1, x0 + 1:x1 - 1] = True
    markers[inner] = 0                                   # 0 = unknown, to be flooded
    markers[inner & (np.abs(f - seed_level) > T)] = 1
    markers[_seed_disk(img.shape, seed, r)] = 2          # 2 = tumor marker
    return watershed(relief, markers) == 2


RAW_FUNCTIONS = {"A_multiotsu": lambda img, roi, v: multi_otsu_raw(img, roi, int(v)),
                 "B_watershed": lambda img, roi, v: watershed_raw(img, roi, v)}


def segment(strategy, img, roi, value):
    """Raw and refined tumor mask of one strategy / parameter setting."""
    from common import roi_centre
    raw = RAW_FUNCTIONS[strategy](img, roi, value)
    return raw, refine_mask(raw, roi_centre(roi))


VARIANTS = [(s, v) for s, cfg in STRATEGIES.items() for v in cfg["values"]]


def main():
    from common import S2, overlay, save_mask, save_panels, setup_section

    sec = setup_section(S2, __doc__)
    for c in tqdm(sec.data, desc="Section 2"):
        panels_raw, panels_ref = [], []
        for strategy, value in VARIANTS:
            raw, refined = segment(strategy, c.image, c.roi, value)
            save_mask(sec, c.case, variant_name(strategy, value), refined)
            if value == STRATEGIES[strategy]["default"]:
                cfg = STRATEGIES[strategy]
                panels_raw.append((overlay(c.image, raw, c.gt), f"{cfg['label']}\nraw, {cfg['param']}={value:g}"))
                panels_ref.append((overlay(c.image, refined, c.gt), f"{cfg['label']}\nrefined"))
        y0, y1, x0, x1 = c.roi
        pad = 30
        crop = (slice(max(0, y0 - pad), y1 + pad), slice(max(0, x0 - pad), x1 + pad))
        save_panels(sec.figures_dir / f"{c.case}_segmentation.png",
                    f"{c.case} - segmentation (red = predicted, green = ground truth)",
                    [(img[crop], cap) for img, cap in panels_raw + panels_ref], ncols=len(STRATEGIES))
    print(f"Outputs: {sec.out_dir}")


if __name__ == "__main__":
    main()
