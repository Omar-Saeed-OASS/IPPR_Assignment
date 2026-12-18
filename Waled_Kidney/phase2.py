"""Phase 2. Segment the kidneys using automatic ROIs. Select the method on training Dice."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import matplotlib
import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes

from kidney_io import OUTPUTS, SPLITS, export_results, get_cases, load_folder, read_png, write_png

matplotlib.use("Agg")
import matplotlib.pyplot as plt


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


def overlay(im, pred, gt):
    color = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
    for mask, rgb in [(gt, (0, 255, 0)), (pred, (255, 0, 0))]:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(color, contours, -1, rgb, 1)
    return color


def save_comparison(split, path, im, gt, predictions, phase1, work):
    original = read_png(phase1 / split / 'normalized' / path.name)
    panels = [(im, 'Anisotropic Diffusion'),
              (predictions['adaptive'], 'Adaptive Local Thresholding'),
              (predictions['region_growing'], 'Seeded Region Growing'),
              (gt, 'Ground Truth: Kidney Label 1'),
              (overlay(original, predictions['adaptive'], gt), 'Adaptive Thresholding Overlay'),
              (overlay(original, predictions['region_growing'], gt), 'Region Growing Overlay')]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (panel, title) in zip(axes.flat, panels):
        ax.imshow(panel, cmap='gray', vmin=0, vmax=1 if panel.dtype == bool else 255)
        ax.set_title(title)
        ax.axis('off')
    fig.suptitle(path.stem + ' | Red: prediction, Green: ground truth')
    fig.tight_layout()
    fig.savefig(work / split / 'comparisons' / path.name, dpi=100)
    plt.close(fig)


def process_cases(split, cases, dataset, phase1, work):
    records = []
    for path in cases[split]:
        im = read_png(phase1 / split / 'final' / path.name)
        if im.dtype != np.uint8:
            raise ValueError(f"Expected an 8-bit image for {path.name}")
        rois = new_rois(im)
        predictions = {'adaptive': adaptive(im, rois), 'region_growing': grow(im, rois)}
        gt = read_png(dataset / split / 'Masks' / path.name) == 1  # Ground truth is used only for evaluation.
        for method, pred in predictions.items():
            dice, iou = evaluate(pred, gt)
            records.append(dict(case_id=path.stem, split=split, method=method, Dice=dice, IoU=iou))
            write_png(work / split / method / path.name, pred.astype(np.uint8)*255)
        save_comparison(split, path, im, gt, predictions, phase1, work)
    return pd.DataFrame(records)


def main():
    OUTPUTS.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUTS) as scratch:
        cv2.setNumThreads(1)
        dataset = load_folder("Kidney_Dataset", scratch)
        phase1 = load_folder("Phase1_Results", scratch)
        if (phase1 / "chosen_method.txt").read_text().strip().lower() != "anisotropic diffusion":
            raise ValueError("Expected the anisotropic diffusion output from Phase 1.")
        cases = get_cases(dataset, (phase1, "final"), (phase1, "normalized"))
        work = Path(scratch) / "Phase2_Results"
        for split in SPLITS:
            for folder in ['adaptive', 'region_growing', 'final', 'comparisons']:
                (work / split / folder).mkdir(parents=True, exist_ok=True)

        train_metrics = process_cases('Training', cases, dataset, phase1, work)
        train_summary = train_metrics.groupby('method')[['Dice', 'IoU']].mean()
        print(train_summary.round(4))
        chosen_method = train_summary.Dice.idxmax()
        print('Selected using Training Dice:', chosen_method)

        test_metrics = process_cases('Testing', cases, dataset, phase1, work)
        metrics = pd.concat([train_metrics, test_metrics], ignore_index=True)
        for split in SPLITS:
            for path in cases[split]:
                shutil.copyfile(work / split / chosen_method / path.name,
                                work / split / 'final' / path.name)
        print('Processed:', sum(len(paths) for paths in cases.values()))

        summary = metrics.groupby(['split', 'method'])[['Dice', 'IoU']].mean()
        print(summary.round(4))
        print('Overall results:')
        print(metrics.groupby('method')[['Dice', 'IoU']].mean().round(4))
        summary.unstack('method')['Dice'].plot(kind='bar', ylim=(0,1), rot=0, figsize=(8,4))
        plt.ylabel('Mean Dice')
        plt.axhline(.75, color='gray', linestyle='--')
        plt.tight_layout()
        plt.savefig(work / "mean_dice.png", dpi=120)
        plt.close()

        metrics.to_csv(work / 'metrics_all_cases.csv', index=False)
        summary.to_csv(work / 'metrics_summary.csv')
        (work / 'chosen_method.txt').write_text(chosen_method)
        (work / 'parameters.txt').write_text(
            f'Adaptive blocks: {BLOCK_SIZES}\nOffsets: {LOCAL_OFFSETS}\nFloors: {MIN_INTENSITIES}\n'
            f'Region growing floors: {GROW_FLOORS}\nLower tolerance: {LOWER_TOLERANCE}\nUpper tolerance: {UPPER_TOLERANCE}\n'
            f'Adaptive weights: {ADAPTIVE_WEIGHTS.tolist()}\nRegion growing weights: {GROW_WEIGHTS.tolist()}\n')

        export_results(work)


if __name__ == "__main__":
    main()
