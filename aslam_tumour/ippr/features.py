"""
features.py
Phase 3: hand-crafted features for one segmented region (a predicted tumour) on one CT slice.

Three groups, as the brief asks:
  shape        size and form of the region, in millimetres (pixel spacing differs between scans)
  first-order  statistics of the grey levels inside the region
  texture      Haralick features from a grey-level co-occurrence matrix (GLCM)

Intensity rule (lecturer's note): no Hounsfield units. The brief's "first-order HU features"
are computed on the normalised 0-255 slice from Phase 0 (body-percentile clipping), never on
raw HU. Because that scale still shifts a little from scan to scan, a few features are also
given relative to the tissue surrounding the region on the same slice, which cancels the shift.

The input image is the normalised slice BEFORE smoothing (<run folder>/phase0/slices/<stem>.png): the Phase 1
diffusion flattens fine texture, and texture is what the GLCM is meant to measure.

Reference
  Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural features for image
  classification. IEEE Transactions on Systems, Man, and Cybernetics, SMC-3(6), 610-621.
  https://doi.org/10.1109/TSMC.1973.4309314
"""
import numpy as np
from scipy import stats
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops

GLCM_LEVELS = 32                       # grey levels after quantisation (keeps the matrix well filled)
GLCM_DISTANCES_MM = (1.0, 3.0)         # neighbour distances, in mm (converted per scan)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")


# --------------------------------------------------------------------------------------------
# Shape
# --------------------------------------------------------------------------------------------

def shape_features(region, pixel_mm):
    """
    Size and form of one connected region (boolean mask).
      area_mm2, perimeter_mm, equiv_diameter_mm, major/minor_axis_mm
      eccentricity  0 = circle, close to 1 = long and thin
      solidity      area / convex hull area (low = irregular, lobulated outline)
      extent        area / bounding-box area
      circularity   4*pi*area / perimeter^2 (1 = perfect circle; ragged outlines score lower)
    Cysts tend to be round and smooth, tumours larger and less regular, and false candidates
    (medulla, partial-volume rims) thin or crescent-shaped.
    """
    reg = regionprops(region.astype(np.uint8))[0]
    area = reg.area * pixel_mm ** 2
    perim = max(reg.perimeter * pixel_mm, 1e-6)
    return {
        "area_mm2": area,
        "perimeter_mm": perim,
        "equiv_diameter_mm": reg.equivalent_diameter_area * pixel_mm,
        "major_axis_mm": reg.axis_major_length * pixel_mm,
        "minor_axis_mm": reg.axis_minor_length * pixel_mm,
        "eccentricity": reg.eccentricity,
        "solidity": reg.solidity,
        "extent": reg.extent,
        "circularity": min(4 * np.pi * area / perim ** 2, 1.0),
    }


# --------------------------------------------------------------------------------------------
# First-order (intensity) statistics
# --------------------------------------------------------------------------------------------

def first_order_features(img, region, context=None):
    """
    Grey-level statistics inside the region, on the normalised 0-255 scale.
      mean, std, median, p10, p90, skewness, kurtosis
      entropy   Shannon entropy of a 32-bin histogram (how mixed the grey levels are)
    If context is given (a ring of tissue around the region, see ring_context):
      rel_mean       region mean / context mean   (below 1 = darker than the tissue around it)
      contrast_std   (context mean - region mean) / context std
    These relative values do not depend on how bright the scan is overall.
    """
    v = img[region].astype(np.float64)
    hist, _ = np.histogram(v, bins=32, range=(0, 256))
    p = hist[hist > 0] / v.size
    out = {
        "mean": v.mean(), "std": v.std(), "median": np.median(v),
        "p10": np.percentile(v, 10), "p90": np.percentile(v, 90),
        "skewness": float(stats.skew(v)) if v.std() > 0 else 0.0,
        "kurtosis": float(stats.kurtosis(v)) if v.std() > 0 else 0.0,
        "entropy": float(-(p * np.log2(p)).sum()),
    }
    if context is not None and context.sum() >= 10:
        c = img[context].astype(np.float64)
        out["rel_mean"] = v.mean() / max(c.mean(), 1e-6)
        out["contrast_std"] = (c.mean() - v.mean()) / max(c.std(), 1e-6)
    else:
        out["rel_mean"], out["contrast_std"] = np.nan, np.nan
    return out


# --------------------------------------------------------------------------------------------
# Texture (GLCM)
# --------------------------------------------------------------------------------------------

def masked_glcm(img, region, levels=GLCM_LEVELS, distances_px=(1,), angles=GLCM_ANGLES):
    """
    GLCM of the pixels inside an irregular region.

    A GLCM counts how often grey level i sits next to grey level j at a given distance and angle.
    The library function works on a whole rectangle, so the region is handled like this:
      1. Quantise the region's pixels to levels 1..L using the region's own min and max
         (data-driven, no fixed intensity values); everything outside the region becomes 0.
      2. Compute the GLCM with L+1 levels on the bounding box.
      3. Drop row and column 0, so pairs that touch an outside pixel are not counted.
      4. Make it symmetric and normalise it so it sums to 1 for each distance/angle.
    """
    rows, cols = np.nonzero(region)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    patch = img[r0:r1, c0:c1].astype(np.float64)
    m = region[r0:r1, c0:c1]
    lo, hi = patch[m].min(), patch[m].max()
    q = np.zeros(patch.shape, np.uint8)
    if hi > lo:
        q[m] = 1 + np.minimum((patch[m] - lo) / (hi - lo) * levels, levels - 1).astype(np.uint8)
    else:
        q[m] = 1
    g = graycomatrix(q, distances=list(distances_px), angles=list(angles),
                     levels=levels + 1, symmetric=True, normed=False).astype(np.float64)
    g = g[1:, 1:, :, :]
    s = g.sum(axis=(0, 1), keepdims=True)
    return g / np.where(s > 0, s, 1)


def texture_features(img, region, pixel_mm):
    """
    Haralick features averaged over the four angles (so the result does not depend on the
    region's orientation), at each distance in GLCM_DISTANCES_MM:
      contrast, dissimilarity  large when neighbouring pixels differ a lot (coarse, mottled)
      homogeneity              large when neighbours are similar (smooth, e.g. a simple cyst)
      energy, ASM              large when a few grey-level pairs dominate (uniform texture)
      correlation              how linearly predictable a pixel is from its neighbour
    Distances are given in mm and converted to pixels, so 1 mm means the same tissue scale on
    every scan.
    """
    d_px = tuple(max(1, int(round(d / pixel_mm))) for d in GLCM_DISTANCES_MM)
    g = masked_glcm(img, region, distances_px=d_px)
    out = {}
    for prop in GLCM_PROPS:
        vals = graycoprops(g, prop)          # shape (n_distances, n_angles)
        for i, d in enumerate(GLCM_DISTANCES_MM):
            out[f"glcm_{prop}_{d:g}mm"] = float(np.nanmean(vals[i]))
    return out


# --------------------------------------------------------------------------------------------
# All features for one region
# --------------------------------------------------------------------------------------------

def ring_context(region, pixel_mm, ring_mm=10.0):
    """Tissue in a ring of ring_mm around the region (outside it): the context for relative features."""
    from ippr.segmentation import dilate, disk_se, mm_to_px
    return dilate(region, disk_se(mm_to_px(ring_mm, pixel_mm))) & ~region


def region_features(img, region, pixel_mm, context=None):
    """Shape + first-order + texture features for one region, as one flat dict."""
    f = {}
    f.update(shape_features(region, pixel_mm))
    f.update({f"fo_{k}": v for k, v in first_order_features(img, region, context).items()})
    f.update(texture_features(img, region, pixel_mm))
    return f
