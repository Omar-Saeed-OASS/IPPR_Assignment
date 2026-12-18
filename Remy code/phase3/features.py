"""
Phase 3 - Feature extraction (kidney tumor)
===========================================

The same functions as Section 1 of phase3.ipynb, kept in a module so the group prototype (app/) can import
them. Features are computed from the Phase 2 tumor mask on the Phase 1 enhanced slice (8-bit, no HU).

    First-order : intensity_mean, intensity_variance, intensity_skewness
    Shape       : area_ratio = mask pixels / slice pixels
                  circularity = 4*pi*A / P^2      (largest contour)
                  solidity    = contour area / convex hull area
    GLCM        : contrast, homogeneity, energy, correlation, averaged over 0, 45, 90, 135 degrees
                  (masked GLCM: pixels outside the mask get level 0, whose row / column is removed)
"""

import cv2
import numpy as np
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops

GLCM_LEVELS = 32
ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

FEATURE_COLUMNS = ["intensity_mean", "intensity_variance", "intensity_skewness",
                   "area_ratio", "circularity", "solidity",
                   "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation"]


def first_order(img, mask):
    v = img[mask].astype(np.float64)
    return {"intensity_mean": v.mean(), "intensity_variance": v.var(), "intensity_skewness": skew(v)}


def shape(mask):
    m = mask.astype(np.uint8)
    contour = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    area, perimeter = m.sum(), cv2.arcLength(contour, True)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    return {"area_ratio": area / m.size,
            "circularity": 4 * np.pi * area / perimeter ** 2,
            "solidity": cv2.contourArea(contour) / hull_area}


def glcm(img, mask):
    """GLCM of the masked region: pixels outside the mask get level 0, whose row / column is then removed,
    so only pairs of tumor pixels are counted."""
    q = (img.astype(np.int32) * GLCM_LEVELS // 256) + 1          # 1..GLCM_LEVELS inside the mask
    q[~mask] = 0
    ys, xs = np.where(mask)
    q = q[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    P = graycomatrix(q, [1], ANGLES, levels=GLCM_LEVELS + 1, symmetric=True)[1:, 1:].astype(np.float64)
    P /= P.sum(axis=(0, 1), keepdims=True)
    return {f"glcm_{p}": graycoprops(P, p).mean() for p in ("contrast", "homogeneity", "energy", "correlation")}


def extract_features(img, mask):
    """The 10 group features of one mask, in the agreed column order (None if the mask is empty)."""
    mask = np.asarray(mask, bool)
    if not mask.any():
        return None
    f = {**first_order(img, mask), **shape(mask), **glcm(img, mask)}
    return {k: float(f[k]) for k in FEATURE_COLUMNS}
