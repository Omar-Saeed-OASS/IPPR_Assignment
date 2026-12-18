"""
seg_metrics.py
Overlap measures for segmentation masks (Phase 2). Standalone: depends only on numpy, so the
rest of the team can copy this one file into their own code and get identical numbers.

Both measures compare a predicted binary mask P with a ground-truth binary mask G:

    Dice(P, G) = 2 |P ∩ G| / (|P| + |G|)
    IoU(P, G)  =   |P ∩ G| / |P ∪ G|          (also called the Jaccard index)

They are related by Dice = 2·IoU / (1 + IoU), so Dice is always >= IoU.

Conventions (agreed for the report):
- If the ground truth is non-empty and the prediction is empty, the score is 0 (a missed organ is
  a failure, not something to skip).
- If both masks are empty the overlap is undefined and NaN is returned. Callers report such
  slices separately (for example as "no false positive"), instead of counting them as 1.0, which
  would inflate the mean.
"""
import numpy as np


def _as_bool(mask):
    return np.asarray(mask).astype(bool)


def dice(pred, gt):
    """Dice similarity coefficient between two binary masks (see module docstring)."""
    p, g = _as_bool(pred), _as_bool(gt)
    total = p.sum() + g.sum()
    if total == 0:
        return float("nan")
    return float(2.0 * np.logical_and(p, g).sum() / total)


def iou(pred, gt):
    """Intersection over union (Jaccard index) between two binary masks."""
    p, g = _as_bool(pred), _as_bool(gt)
    union = np.logical_or(p, g).sum()
    if union == 0:
        return float("nan")
    return float(np.logical_and(p, g).sum() / union)


def precision_recall(pred, gt):
    """
    Pixel precision |P ∩ G| / |P| and recall |P ∩ G| / |G|.
    Not asked for by the brief, but they tell *how* a mask failed: low precision means it leaked
    into other tissue, low recall means it missed part of the organ. Used to label failure cases.
    """
    p, g = _as_bool(pred), _as_bool(gt)
    inter = np.logical_and(p, g).sum()
    prec = float(inter / p.sum()) if p.sum() else float("nan")
    rec = float(inter / g.sum()) if g.sum() else float("nan")
    return prec, rec


def overlap_scores(pred, gt):
    """All four numbers at once, as a dict (handy for building per-slice tables)."""
    prec, rec = precision_recall(pred, gt)
    return {"dice": dice(pred, gt), "iou": iou(pred, gt), "precision": prec, "recall": rec}
