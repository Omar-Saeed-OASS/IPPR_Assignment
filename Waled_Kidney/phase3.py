"""Phase 3. Calculate the group's ten numeric features on the predicted region."""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull
from scipy.stats import skew


INTENSITY_FEATURES = ['intensity_mean', 'intensity_variance', 'intensity_skewness']


def intensity_features(im, mask):
    pixels = im[mask].astype(float)
    if not pixels.size:
        return dict.fromkeys(INTENSITY_FEATURES, np.nan)
    variance = pixels.var()
    return {
        'intensity_mean': pixels.mean(),
        'intensity_variance': variance,
        'intensity_skewness': skew(pixels) if variance > 0 else 0.0
    }


SHAPE_FEATURES = ["area_ratio", "circularity", "solidity"]


def component_shape(mask):
    border = mask & ~ndi.binary_erosion(mask)
    # Perimeter weights for horizontal, vertical and diagonal boundary steps.
    codes = ndi.convolve(border.astype(int), [[10, 2, 10], [2, 1, 2], [10, 2, 10]], mode="constant")
    weights = np.zeros(50)
    weights[[5, 7, 15, 17, 25, 27]] = 1
    weights[[21, 33]] = np.sqrt(2)
    weights[[13, 23]] = (1 + np.sqrt(2)) / 2
    perimeter = weights[codes].sum()
    # Rasterize the convex hull of the outer pixel edges.
    offsets = np.array([[0.5, 0], [-0.5, 0], [0, 0.5], [0, -0.5]])
    points = (np.argwhere(border)[:, None, :] + offsets).reshape(-1, 2)
    hull = ConvexHull(points)
    y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
    inside = np.ones_like(mask)
    for a, b, c in hull.equations:
        inside &= (a * y + b * x + c <= 1e-10)
    area = mask.sum()
    return area, 4 * np.pi * area / max(perimeter**2, 1), area / inside.sum()


def shape_features(mask):
    labels, count = ndi.label(mask, structure=np.ones((3, 3)))
    if not count:
        return dict.fromkeys(SHAPE_FEATURES, np.nan)
    measurements = [component_shape(labels == n) for n in range(1, count + 1)]
    areas, circularity, solidity = np.asarray(measurements).T
    return {
        "area_ratio": areas.sum() / mask.size,
        "circularity": np.average(circularity, weights=areas),
        "solidity": np.average(solidity, weights=areas)
    }


LEVELS = 32
DISTANCE = 1
ANGLES = {0: (0, 1), 45: (1, 1), 90: (1, 0), 135: (1, -1)}
GLCM_PROPERTIES = ['contrast', 'homogeneity', 'energy', 'correlation']
TEXTURE_FEATURES = ['glcm_' + p for p in GLCM_PROPERTIES]


def masked_glcm(im, mask, dy, dx):
    # Count only pairs inside the predicted kidney mask.
    h, w = im.shape
    a = np.s_[max(0, -dy):min(h, h-dy), max(0, -dx):min(w, w-dx)]
    b = np.s_[max(0, dy):min(h, h+dy), max(0, dx):min(w, w+dx)]
    valid = mask[a] & mask[b]
    pairs = im[a][valid]*LEVELS + im[b][valid]
    matrix = np.bincount(pairs, minlength=LEVELS**2).reshape(LEVELS, LEVELS)
    matrix = matrix + matrix.T
    return matrix / max(matrix.sum(), 1)


def glcm_values(p):
    i, j = np.indices(p.shape)
    mean = (i * p).sum()
    variance = ((i - mean)**2 * p).sum()
    covariance = ((i - mean) * (j - mean) * p).sum()
    return {
        "glcm_contrast": ((i - j)**2 * p).sum(),
        "glcm_homogeneity": (p / (1 + (i - j)**2)).sum(),
        "glcm_energy": np.sqrt((p**2).sum()),
        "glcm_correlation": covariance / variance if variance > 1e-30 else 1.0
    }


def texture_features(im, mask):
    quantized = im.astype(np.int32)*LEVELS // 256
    rows = []
    for angle, (dy, dx) in ANGLES.items():
        matrix = masked_glcm(quantized, mask, dy*DISTANCE, dx*DISTANCE)
        values = {name: np.nan for name in TEXTURE_FEATURES}
        if matrix.any():
            values = glcm_values(matrix)
        rows.append({'angle': angle, **values})
    table = pd.DataFrame(rows)
    return table[TEXTURE_FEATURES].mean().to_dict(), table


FEATURES = INTENSITY_FEATURES + SHAPE_FEATURES + TEXTURE_FEATURES


def extract_features(image, pipeline_mask):
    """A pandas-compatible record in the agreed order, independent of the reference."""
    mask = np.asarray(pipeline_mask, dtype=bool)
    if image.shape != mask.shape:
        raise ValueError("Enhanced image and prediction must have the same shape.")
    if not mask.any():
        # Keep failed cases in the results, with missing measurements explicitly marked.
        return pd.Series(index=FEATURES, dtype="float64").to_dict()
    texture, _ = texture_features(image, mask)
    values = {**intensity_features(image, mask), **shape_features(mask), **texture}
    return pd.Series(values, index=FEATURES, dtype="float64").to_dict()
