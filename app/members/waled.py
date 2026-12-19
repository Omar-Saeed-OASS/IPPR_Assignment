"""Waled (healthy kidney): code from Waled_Kidney/phase1.py, phase2.py and phase3.py."""

import numpy as np

from Waled_Kidney import phase1, phase2, phase3

KEY = "waled"
NAME = "Waled"
ORGAN = "kidney"
TRUE_LABEL = 0
DATASET = "shared"                 # test set in app/data/shared/
DATASET_NOTE = "KiTS23 cases 440-449 (shared test set), slices from Remy code/reading.py"
PHASE1 = "Central P10-P99 percentile normalisation + Perona-Malik anisotropic diffusion (10 iterations, κ = 15)"
BEST = "Adaptive local thresholding (Gaussian, multi-scale)"
SECOND = "Seeded region growing (centroid seeds)"
GT_RULE = "Label 1 (both kidneys)"
NOTE = "Fully automatic: two kidney search regions are placed from a spine landmark found in the image."


def ground_truth(labels):
    return labels == 1


def run(raw16, gt, pixel_mm):
    enhanced = phase1.enhance(raw16)
    best = np.asarray(phase2.segment(enhanced, method="adaptive"), bool)
    second = np.asarray(phase2.segment(enhanced, method="region_growing"), bool)
    features = phase3.extract_features(enhanced, best)
    if not all(np.isfinite(v) for v in features.values()):
        features = None
    return {"enhanced": enhanced, "best": best, "second": second,
            "features": {k: float(v) for k, v in features.items()} if features else None}
