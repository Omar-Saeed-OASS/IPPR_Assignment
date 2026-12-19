"""Aslam (renal tumour): code from aslam_tumour/ippr and aslam_tumour/scripts (Run 8, locked parameters)."""

import numpy as np

from ippr.ct_utils import LABEL_TUMOUR, body_mask, normalise_slice
from ippr.enhancement import anisotropic_diffusion
from ippr.segmentation import prepare_slice
from ippr.tumour_segmentation import add_body_edge, tumour_adaptive, tumour_kmeans
from scripts.export_team_features import largest_component, team_features
from scripts.run_phase1 import PARAMS as PHASE1_PARAMS
from scripts.run_phase2_tumour import PARAMS as PHASE2_PARAMS

KEY = "aslam"
NAME = "Aslam"
ORGAN = "tumour"
TRUE_LABEL = 1
DATASET = "aslam"                 # test set in app/data/aslam/
DATASET_NOTE = ("Aslam's own test patients (509-583): one tumour slice per patient, the largest-tumour slice of his "
                "test set (the slice his features file uses; his report evaluates all 22 test slices), "
                "extracted as in Remy code/reading.py")
PHASE1 = "Body P5-P99 percentile normalisation + Perona-Malik anisotropic diffusion (30 iterations, κ = 10, γ = 0.2)"
BEST = "Adaptive local thresholding (Sauvola-style, 250 mm block)"
SECOND = "k-means clustering of grey levels (k = 16)"
GT_RULE = "Label 2 (all tumour pixels)"
NOTE = "Fully automatic: the whole body is searched, no ROI. Sizes are in mm (pixel spacing from the NIfTI header)."


def ground_truth(labels):
    return labels == LABEL_TUMOUR


def run(raw16, gt, pixel_mm):
    raw = raw16.astype(np.float32)
    # Phase 1 (frozen): percentile normalisation -> anisotropic diffusion (the Phase 2 input)
    norm = normalise_slice(raw, body_mask(raw), percentiles=PHASE1_PARAMS["normalise"]["percentiles"])
    smoothed = anisotropic_diffusion(norm, **PHASE1_PARAMS["anisotropic"])

    # Phase 2: shared body / spine preparation, then both strategies with the locked parameters
    prep = prepare_slice(raw, pixel_mm, PHASE2_PARAMS["region"])
    add_body_edge(prep, pixel_mm, PHASE2_PARAMS["shared"])
    best, _ = tumour_adaptive(smoothed, prep, pixel_mm, {**PHASE2_PARAMS["shared"], **PHASE2_PARAMS["A_adaptive"]})
    second, _ = tumour_kmeans(smoothed, prep, pixel_mm, {**PHASE2_PARAMS["shared"], **PHASE2_PARAMS["B_kmeans"]})
    best, second = np.asarray(best, bool), np.asarray(second, bool)

    # Phase 3: features of the largest piece of the best mask, on the normalised (unsmoothed) slice
    features = None
    if best.any():
        features = {k: float(v) for k, v in team_features(norm, largest_component(best), pixel_mm).items()}
    return {"enhanced": smoothed, "best": best, "second": second, "features": features}
