"""Omar (healthy kidney): code from Omar code/kidney_pipeline_om.py."""

import numpy as np

from kidney_pipeline_om import (extract_roi_features, load_uint8_ct, phase_1_process,
                                phase_2_process)

KEY = "omar"
NAME = "Omar"
ORGAN = "kidney"
TRUE_LABEL = 0
DATASET = "omar"                 # test set in app/data/omar/
DATASET_NOTE = "KiTS23 cases 50-59, slices from Omar's own extraction (Omar code/extract_slices.py, 8-bit HU-free)"
PHASE1 = ("HU-free body P2-P98 normalisation (at slice extraction) → adaptive local noise reduction (5 × 5) → "
          "CLAHE (clip 1, 3 × 3 tiles) → Butterworth low-pass (D0 = 100, n = 2)")
BEST = "Marker-controlled watershed (Scharr gradient)"
SECOND = None            # Omar's code has one segmentation algorithm only
GT_RULE = "Label 1 (both kidneys)"
NOTE = "Fully automatic. Features are measured on the normalised 8-bit slice, inside the largest kidney region."


def ground_truth(labels):
    return labels == 1


def run(raw16, gt, pixel_mm):
    normalised = load_uint8_ct(raw16)            # 16-bit -> body-percentile normalised uint8
    enhanced = phase_1_process(normalised)
    best = phase_2_process(enhanced) > 0
    return {"enhanced": enhanced, "best": best, "second": None,
            "features": extract_roi_features(normalised, best.astype(np.uint8))}
