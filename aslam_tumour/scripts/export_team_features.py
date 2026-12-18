"""
export_team_features.py
Phase 3 (i), feature extraction: one row of tumour features per patient, in the 12-column format
the group agreed for the shared classifier (Phase 3 ii, group work):

  case_id, label,
  intensity_mean, intensity_variance, intensity_skewness,          first-order
  area_ratio, circularity, solidity,                               shape
  glcm_contrast, glcm_homogeneity, glcm_energy, glcm_correlation   texture (GLCM)

How each row is built
  * Slice: of the patient's slices in the run, the one with the largest tumour area.
  * Region: the Phase 2 predicted tumour mask of --strategy on that slice (largest connected
    piece), i.e. features from the segmented ROI, as the brief asks. The ground truth never
    shapes the region.
  * Image: the normalised 0-255 slice from Phase 0 (body-percentile clipping, no HU), before
    smoothing, so the GLCM sees the original texture.
  * area_ratio: region pixels / all pixels in the slice (the group's choice; it depends on the
    field of view, so it is not a physical size).
  * Texture: masked GLCM from ippr/features.py (32 grey levels, 1 mm neighbour distance,
    averaged over 0, 45, 90 and 135 degrees).
  * label (the group's scheme), from the ground truth under the predicted region, the same way
    Dice uses it:
      1 = tumour   at least --min-precision of the region is tumour (label 2)
      0 = healthy  at least --min-precision of the region is healthy kidney (label 1)
      2 = unknown  anything else (another structure picked), or an empty prediction
    A patient with an empty prediction gets label 2 and empty feature cells, so every patient
    has a row.

Output: <work>/phase3/team_features/features.csv (training patients) and features_test.csv
(test patients), plus slices_used.csv (which slice each row comes from).

Usage (from tumour_cad, after scripts.run_phase2_tumour):
    python -m scripts.export_team_features
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from skimage.measure import label as cc_label, regionprops

from ippr import paths
from ippr.ct_utils import LABEL_KIDNEY, LABEL_TUMOUR
from ippr.features import shape_features, texture_features

COLUMNS = ["case_id", "label", "intensity_mean", "intensity_variance", "intensity_skewness",
           "area_ratio", "circularity", "solidity", "glcm_contrast", "glcm_homogeneity",
           "glcm_energy", "glcm_correlation"]


def largest_component(mask):
    """Keep only the biggest connected piece of a boolean mask."""
    lab = cc_label(mask, connectivity=2)
    if lab.max() <= 1:
        return mask
    biggest = max(regionprops(lab), key=lambda r: r.area).label
    return lab == biggest


def region_label(region, gt, min_precision):
    """Group label of a predicted region from the ground truth under it (see the module docstring)."""
    tum = (region & (gt == LABEL_TUMOUR)).sum() / region.sum()
    healthy = (region & (gt == LABEL_KIDNEY)).sum() / region.sum()
    return 1 if tum >= min_precision else (0 if healthy >= min_precision else 2)


def tumour_row(case, stem, pixel_mm, slices_dir, mask_dir, min_precision=0.5):
    """Feature row for the predicted tumour on one slice, in the group's column layout."""
    img = np.array(Image.open(slices_dir / f"{stem}.png").convert("L"))
    gt = np.load(slices_dir / f"{stem}_mask.npy")
    pred = np.load(Path(mask_dir) / f"{stem}_tumour.npy").astype(bool)
    if not pred.any():
        return {"case_id": case, "label": 2}
    region = largest_component(pred)
    return {"case_id": case, "label": region_label(region, gt, min_precision),
            **team_features(img, region, pixel_mm)}


def team_features(img, region, pixel_mm):
    """The 10 group features of one region on the normalised 0-255 slice (also used by the group app)."""
    v = img[region].astype(np.float64)
    shape = shape_features(region, pixel_mm)
    tex = texture_features(img, region, pixel_mm)
    return {
        "intensity_mean": v.mean(),
        "intensity_variance": v.var(),
        "intensity_skewness": float(stats.skew(v)) if v.std() > 0 else 0.0,
        "area_ratio": region.sum() / region.size,
        "circularity": shape["circularity"],
        "solidity": shape["solidity"],
        "glcm_contrast": tex["glcm_contrast_1mm"],
        "glcm_homogeneity": tex["glcm_homogeneity_1mm"],
        "glcm_energy": tex["glcm_energy_1mm"],
        "glcm_correlation": tex["glcm_correlation_1mm"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(paths.OUTPUTS), help="run folder (default: the main run)")
    ap.add_argument("--strategy", default="A_adaptive", help="Phase 2 strategy whose masks are used")
    ap.add_argument("--min-precision", type=float, default=0.5)
    args = ap.parse_args()

    man = pd.read_csv(paths.manifest(args.work))
    best = man.loc[man.groupby("case").tumour_px.idxmax()]     # one slice per patient

    slices_dir = paths.slices(args.work)
    mask_dir = paths.masks(args.work, args.strategy)
    rows = {"train": [], "test": []}
    for r in best.itertuples():
        rows[r.split].append(tumour_row(r.case, r.stem, r.pixel_mm, slices_dir, mask_dir,
                                        args.min_precision))

    out = paths.phase3_results(args.work, "team_features")
    out.mkdir(parents=True, exist_ok=True)
    for split, fname in [("train", "features.csv"), ("test", "features_test.csv")]:
        df = pd.DataFrame(rows[split], columns=COLUMNS).sort_values("case_id")
        df.to_csv(out / fname, index=False)
        print(f"{split}: {len(df)} patients, labels {df.label.value_counts().sort_index().to_dict()} -> {out / fname}")
    best[["case", "stem", "split", "tumour_px"]].to_csv(out / "slices_used.csv", index=False)


if __name__ == "__main__":
    main()
