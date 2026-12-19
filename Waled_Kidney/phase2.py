"""Phase 2. Segment both kidneys from the enhanced slice alone."""

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes


def anchor(im):
    h, w = im.shape
    Y, X = np.ogrid[:h, :w]
    blur = cv2.GaussianBlur(im, (0, 0), 7)
    # Find a bright central landmark near the expected spine location.
    score = blur.astype(float) * np.exp(
        -((X-.5*w)/(.075*w))**2/2 - ((Y-.62*h)/(.12*h))**2/2)
    score[(Y<.49*h)|(Y>.79*h)|(X<.38*w)|(X>.63*w)] = 0
    return np.unravel_index(score.argmax(), im.shape)


def new_rois(im):
    h, w = im.shape
    Y, X = np.ogrid[:h, :w]
    sy, sx = anchor(im)
    out = []
    for side in [-1, 1]:
        cx, cy = sx + side*.185*w, sy - .035*h
        dist = ((X-cx)/(.12*w))**2 + ((Y-cy)/(.13*h))**2
        roi = (dist<2.6) & ((X-sx)*side>.07*w) & (Y>.32*h) & (Y<.83*h)
        # A blank slice can put the landmark outside both valid search areas.
        if roi.any():
            out.append((roi, np.exp(-dist/2)))
    return out


def kernel(n):
    r = n // 2
    y, x = np.ogrid[-r:r+1, -r:r+1]
    return (abs(x) + abs(y) <= 1.5*r + 0.5).astype(np.uint8)


def morph(mask, op, n):
    return cv2.morphologyEx(mask.astype(np.uint8), op, kernel(n)) > 0


def post(mask, roi, n):
    mask = morph(mask, cv2.MORPH_CLOSE, n)
    mask = morph(mask, cv2.MORPH_OPEN, 3)
    return binary_fill_holes(mask) & roi


def score_features(mask, eroded_roi, prior, smoothed, original):
    area = mask.sum()
    if not 600 <= area <= 12000:
        return None
    inner = mask & ~morph(mask, cv2.MORPH_ERODE, 7)
    outer = morph(mask, cv2.MORPH_DILATE, 7) & ~mask
    if not inner.any() or not outer.any():
        return None

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    compactness = 4*np.pi*area / max(perimeter**2, 1)
    location = prior[mask].mean()
    size = np.exp(-0.5*(np.log(area/3900)/0.65)**2)
    contrast = smoothed[inner].mean() - smoothed[outer].mean()
    border = np.count_nonzero(inner & ~eroded_roi) / inner.sum()
    brightness = original[mask].mean()/255
    # Feature order: location, size, shape, contrast, border, brightness.
    return np.array([np.log(max(location, 1e-5)), np.log(max(size, 1e-5)),
                     np.log(max(compactness, 0.05)), contrast/50, border, brightness])


def crop_roi(roi):
    yy, xx = np.where(roi)
    h, w = roi.shape
    return np.s_[max(0, yy.min()-10):min(h, yy.max()+11),
                 max(0, xx.min()-10):min(w, xx.max()+11)]


def components(mask):
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    for i in range(1, count):
        if 350 <= stats[i, cv2.CC_STAT_AREA] <= 15000:
            yield labels == i, centroids[i]


def add_candidate(candidates, mask, roi, eroded, prior, smoothed, original, closing):
    mask = post(mask, roi, closing)
    features = score_features(mask, eroded, prior, smoothed, original)
    if features is not None:
        candidates.append((mask, features))


def best_candidate(candidates, weights, shape):
    if not candidates:
        return np.zeros(shape, bool)
    return max(candidates, key=lambda c: c[1] @ weights)[0]


BLOCK_SIZES = [61, 81, 101]
LOCAL_OFFSETS = [2, 5, 10]
MIN_INTENSITIES = [65, 100, 140]
ADAPTIVE_WEIGHTS = np.array([2, 0.5, 0.5, 2, -1, 0.5])
ADAPTIVE_OPEN, ADAPTIVE_CLOSE = 3, 11


def adaptive(im, rois):
    smooth = cv2.GaussianBlur(im, (5, 5), 0)
    thresholds = [
        (cv2.adaptiveThreshold(im, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
         cv2.THRESH_BINARY, block, -offset) > 0) & (im >= floor)
        for block in BLOCK_SIZES for offset in LOCAL_OFFSETS for floor in MIN_INTENSITIES]
    output = np.zeros(im.shape, bool)
    for roi, prior in rois:
        sl = crop_roi(roi)
        roi, prior = roi[sl], prior[sl]
        eroded = morph(roi, cv2.MORPH_ERODE, 7)
        candidates = []
        for threshold in thresholds:
            mask = morph(threshold[sl] & roi, cv2.MORPH_OPEN, ADAPTIVE_OPEN)
            for region, _ in components(mask):
                add_candidate(candidates, region, roi, eroded, prior,
                              smooth[sl], im[sl], ADAPTIVE_CLOSE)
        output[sl] |= best_candidate(candidates, ADAPTIVE_WEIGHTS, roi.shape)
    return output


GROW_FLOORS = list(range(65, 221, 15))
LOWER_TOLERANCE, UPPER_TOLERANCE = 100, 120
GROW_CONNECTIVITY = 8
GROW_OPEN, GROW_CLOSE = 5, 9
GROW_WEIGHTS = np.array([2, 0.5, 1, 2, -1, 0.5])


def centroid_seed(region, centroid):
    cx, cy = centroid
    x, y = int(round(cx)), int(round(cy))
    if not region[y, x]:
        ys, xs = np.where(region)
        j = np.argmin((xs-cx)**2 + (ys-cy)**2)
        x, y = int(xs[j]), int(ys[j])
    return x, y


def grow_from_seed(im, roi, seed, floor):
    x, y = seed
    intensity = int(im[y, x])
    lo = max(floor, intensity - LOWER_TOLERANCE)
    hi = min(255, intensity + UPPER_TOLERANCE)
    if intensity < lo:
        return None
    flood = np.pad((~roi).astype(np.uint8), 1)
    flags = (GROW_CONNECTIVITY | cv2.FLOODFILL_FIXED_RANGE |
             cv2.FLOODFILL_MASK_ONLY | (2 << 8))
    cv2.floodFill(im.copy(), flood, seed, 0, loDiff=intensity-lo,
                  upDiff=hi-intensity, flags=flags)
    return flood[1:-1, 1:-1] == 2


def grow(im, rois):
    smooth = cv2.GaussianBlur(im, (5, 5), 0)
    output = np.zeros(im.shape, bool)
    for roi, prior in rois:
        sl = crop_roi(roi)
        roi, prior, intensity = roi[sl], prior[sl], smooth[sl]
        eroded = morph(roi, cv2.MORPH_ERODE, 7)
        candidates = []
        for floor in GROW_FLOORS:
            proposal = morph((intensity >= floor) & roi, cv2.MORPH_OPEN, GROW_OPEN)
            for region, centroid in components(proposal):
                seed = centroid_seed(region, centroid)
                mask = grow_from_seed(intensity, roi, seed, floor)
                if mask is not None:
                    add_candidate(candidates, mask, roi, eroded, prior,
                                  intensity, im[sl], GROW_CLOSE)
        output[sl] |= best_candidate(candidates, GROW_WEIGHTS, roi.shape)
    return output


def evaluate(pred, gt):
    if pred.shape != gt.shape:
        raise ValueError('Image and mask shape mismatch')
    intersection = np.count_nonzero(pred & gt)
    union = np.count_nonzero(pred | gt)
    total = pred.sum() + gt.sum()
    dice = 2 * intersection / total if total else 1.0
    iou = intersection / union if union else 1.0
    return dice, iou


def segment(image, method="adaptive"):
    """Adaptive thresholding won on training Dice. Keep the method fixed on test data."""
    methods = {"adaptive": adaptive, "region_growing": grow}
    if method not in methods:
        raise ValueError(f"Unknown method {method!r}. Choose from {list(methods)}.")
    if image.min() == image.max():
        return np.zeros_like(image, dtype=bool)
    return methods[method](image, new_rois(image))


def compare_methods(image, kidney_reference):
    """Evaluate both strategies without selecting a winner per patient."""
    results = {}
    for method in ("adaptive", "region_growing"):
        pred = segment(image, method)
        dice, iou = evaluate(pred, kidney_reference)
        results[method] = {"mask": pred, "dice": float(dice), "iou": float(iou)}
    return results
