"""Remy (renal tumour): code from Remy code/phase1, phase2 and phase3."""

import cv2
import numpy as np

from . import FOLDERS, MemberError, load_file_module

# Remy's own modules (Remy code/phase2 is on sys.path; phase1 and phase3 are loaded by file path,
# because Remy's phase1 folder has its own common.py that would shadow the Phase 2 one).
from common import largest_component, roi_centre, simulate_roi   # Remy code/phase2/common.py
from s1_morphology import refine_mask                             # Remy code/phase2/s1_morphology.py
from s2_segmentation import multi_otsu_raw, watershed_raw         # Remy code/phase2/s2_segmentation.py

_s1 = load_file_module("remy_s1_normalization", FOLDERS["remy"] / "phase1" / "s1_normalization.py")
_features = load_file_module("remy_features", FOLDERS["remy"] / "phase3" / "features.py")

KEY = "remy"
NAME = "Remy"
ORGAN = "tumour"
TRUE_LABEL = 1
DATASET = "shared"                 # test set in app/data/shared/
DATASET_NOTE = "KiTS23 cases 440-449 (shared test set), slices from Remy code/reading.py"
PHASE1 = "Body P2-P98 percentile normalisation + bilateral filter (d = 9, σr = 30, σs = 5)"
BEST = "Marker-controlled watershed (T = 65)"
SECOND = "Multi-Otsu thresholding (K = 4)"
GT_RULE = "Label 2 (tumour), largest connected lesion"
NOTE = ("Semi-automatic protocol: both algorithms run inside a loose ROI (the lesion's bounding box + 25 % "
        "per side) seeded at its centre, simulated from the annotation. The ROI is not drawn.")

WATERSHED_T = 65
MULTI_OTSU_K = 4
BILATERAL = (9, 30, 5)           # d, sigmaColor, sigmaSpace


def ground_truth(labels):
    return largest_component(labels == 2)


def enhance(raw16):
    """Phase 1 (frozen): body-percentile normalisation to 8 bit, then the bilateral filter."""
    norm = _s1.percentile_normalize(raw16, 2.0, 98.0)
    return cv2.bilateralFilter(norm, *BILATERAL)


def run(raw16, gt, pixel_mm):
    if gt is None or not gt.any():
        raise MemberError("Remy's semi-automatic protocol places the ROI from the tumour annotation, "
                          "and this slice has no tumour.")
    enhanced = enhance(raw16)
    roi = simulate_roi(gt)
    seed = roi_centre(roi)
    best = refine_mask(watershed_raw(enhanced, roi, WATERSHED_T), seed)
    second = refine_mask(multi_otsu_raw(enhanced, roi, MULTI_OTSU_K), seed)
    return {"enhanced": enhanced, "best": np.asarray(best, bool), "second": np.asarray(second, bool),
            "features": _features.extract_features(enhanced, best)}
