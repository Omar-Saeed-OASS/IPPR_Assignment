"""
Phase 2 - Section 1: Morphological Processing with Custom Structuring Elements
==============================================================================

Structuring elements (SE) are built here from their definitions (not taken from a library):
    Disk    B_r = {(i, j) : i^2 + j^2 <= r^2}         isotropic, matches round tumor boundaries
    Cross   B_r = {(i, j) : i = 0 or j = 0, |i|,|j| <= r}  4-connected, only cuts thin vertical/horizontal links
    Square  B_r = {(i, j) : |i|, |j| <= r}             8-connected, strongest effect at corners

Binary morphology of a mask A by an SE B:
    Erosion   A ⊖ B = {z : B_z ⊆ A}                   shrinks the mask, removes objects smaller than B
    Dilation  A ⊕ B = {z : (B̂)_z ∩ A ≠ ∅}             grows the mask, bridges small gaps
    Opening   A ∘ B = (A ⊖ B) ⊕ B                     removes thin bridges / spurs -> disconnects the
                                                       tumor from touching tissue of similar intensity
    Closing   A • B = (A ⊕ B) ⊖ B                     fills narrow gaps and dents in the boundary
    Hole filling: the complement of the background region connected to the image border
                  (flood fill from the border) -> fills internal void spaces (necrotic / cystic parts)
    Convex hull: smallest convex set containing A -> restores the compact outline of a heterogeneous mass

Mask refinement applied to every raw segmentation of Section 2 (refine_mask):
    1. Opening with a disk (r = OPEN_R)          cut leaks into neighbouring tissue
    2. Keep the connected component at the seed  (fallback: the largest component)
    3. Closing with a disk (r = CLOSE_R)         smooth the boundary
    4. Hole filling                              fill internal voids
    5. Convex hull                               compact tumor shape

Outputs (phase2_output/<split>/s1_morphology/)
    structuring_elements.png               the custom SEs
    figures/<case>_morphology.png           raw mask -> erosion, dilation, opening, closing, refined mask
                                            (raw mask = Multi-Otsu class at the seed, Strategy A of Section 2)
"""

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import convex_hull_image
from tqdm import tqdm

OPEN_R, CLOSE_R = 2, 3


# ---------------------------------------------------------------------------
# Custom structuring elements
# ---------------------------------------------------------------------------
def disk_se(r):
    i, j = np.mgrid[-r:r + 1, -r:r + 1]
    return (i ** 2 + j ** 2 <= r ** 2).astype(np.uint8)


def cross_se(r):
    se = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
    se[r, :] = se[:, r] = 1
    return se


def square_se(r):
    return np.ones((2 * r + 1, 2 * r + 1), np.uint8)


# ---------------------------------------------------------------------------
# Morphological operators on boolean masks
# ---------------------------------------------------------------------------
def erode(mask, se):
    return cv2.erode(mask.astype(np.uint8), se).astype(bool)


def dilate(mask, se):
    return cv2.dilate(mask.astype(np.uint8), se).astype(bool)


def opening(mask, se):
    return dilate(erode(mask, se), se)


def closing(mask, se):
    return erode(dilate(mask, se), se)


def fill_holes(mask):
    return ndi.binary_fill_holes(mask)


def component_at(mask, point):
    """Connected component containing `point` (y, x); the largest component if the point is background."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(mask.shape, bool)
    lab = labels[point]
    if lab == 0:
        lab = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == lab


def refine_mask(raw, seed, open_r=OPEN_R, close_r=CLOSE_R, hull=True):
    """Morphological post-processing shared by all segmentation strategies."""
    m = opening(raw, disk_se(open_r))
    if not m[seed]:                 # opening removed the seed region entirely (tiny tumor) -> skip it
        m = raw
    m = component_at(m, seed)
    m = fill_holes(closing(m, disk_se(close_r)))
    if hull and m.sum() > 20:
        m = convex_hull_image(m)
    return m


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def save_se_figure(path):
    import matplotlib.pyplot as plt
    ses = [(disk_se(OPEN_R), f"Disk r={OPEN_R} (opening)"), (disk_se(CLOSE_R), f"Disk r={CLOSE_R} (closing)"),
           (cross_se(2), "Cross r=2"), (square_se(2), "Square r=2")]
    fig, axes = plt.subplots(1, len(ses), figsize=(3.2 * len(ses), 3.6))
    for ax, (se, title) in zip(axes, ses):
        ax.imshow(se, cmap="Blues", vmin=0, vmax=1.3)
        for (i, j), v in np.ndenumerate(se):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Custom structuring elements", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    from common import S1, overlay, roi_centre, save_panels, setup_section
    from s2_segmentation import multi_otsu_raw

    sec = setup_section(S1, __doc__)
    save_se_figure(sec.out_dir / "structuring_elements.png")
    se_open, se_close = disk_se(OPEN_R), disk_se(CLOSE_R)
    for c in tqdm(sec.data, desc="Section 1"):
        seed = roi_centre(c.roi)
        raw = multi_otsu_raw(c.image, c.roi, classes=3)
        y0, y1, x0, x1 = c.roi
        pad = 20
        crop = (slice(max(0, y0 - pad), y1 + pad), slice(max(0, x0 - pad), x1 + pad))
        steps = [(raw, "Raw mask (Multi-Otsu class at seed)"),
                 (erode(raw, se_open), f"Erosion, disk r={OPEN_R}"),
                 (dilate(raw, se_open), f"Dilation, disk r={OPEN_R}"),
                 (opening(raw, se_open), f"Opening, disk r={OPEN_R}"),
                 (closing(raw, se_close), f"Closing, disk r={CLOSE_R}"),
                 (refine_mask(raw, seed), "Refined: open, seed component,\nclose, fill holes, convex hull")]
        panels = [(overlay(c.image, m, c.gt)[crop], cap) for m, cap in steps]
        save_panels(sec.figures_dir / f"{c.case}_morphology.png",
                    f"{c.case} - morphological operations (red = mask, green = ground truth)",
                    panels, ncols=3)
    print(f"Outputs: {sec.out_dir}")


if __name__ == "__main__":
    main()
