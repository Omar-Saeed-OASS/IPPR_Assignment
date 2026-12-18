"""
visualise.py
Contour overlays for Phase 2 results, written so the prototype GUI can reuse them.

Colour convention (from the brief): predicted contour in RED, ground-truth contour in GREEN.
All functions return plain RGB uint8 arrays, so the same images can go into matplotlib figures,
be saved with cv2.imwrite, or be shown in a Tkinter / PyQt window.
"""
import cv2
import numpy as np

RED = (255, 0, 0)
GREEN = (0, 255, 0)
YELLOW = (255, 255, 0)   # second predicted structure in the "combined" view
CYAN = (0, 255, 255)     # second ground-truth structure in the "combined" view


def to_rgb(gray):
    """Grey 0-255 image -> 3-channel RGB copy that contours can be drawn on."""
    g = np.clip(gray, 0, 255).astype(np.uint8)
    return np.dstack([g, g, g])


def draw_contour(rgb, mask, colour, thickness=1):
    """Draw the outline of a binary mask onto an RGB image (in place) and return it."""
    m = np.asarray(mask).astype(np.uint8)
    if m.any():
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, contours, -1, colour, thickness)
    return rgb


def overlay(gray, pred, gt=None, thickness=1):
    """One organ: red = predicted, green = ground truth (gt may be None, e.g. a new scan)."""
    rgb = to_rgb(gray)
    if gt is not None:
        draw_contour(rgb, gt, GREEN, thickness)
    draw_contour(rgb, pred, RED, thickness)
    return rgb


def overlay_combined(gray, pred_1, pred_2, gt_1=None, gt_2=None, thickness=1):
    """
    Two structures in one picture, for the GUI's combined view (e.g. a teammate's organ mask and
    this tumour mask). Structure 1: red predicted / green ground truth.
    Structure 2: yellow predicted / cyan ground truth.
    """
    rgb = to_rgb(gray)
    if gt_1 is not None:
        draw_contour(rgb, gt_1, GREEN, thickness)
    if gt_2 is not None:
        draw_contour(rgb, gt_2, CYAN, thickness)
    draw_contour(rgb, pred_1, RED, thickness)
    draw_contour(rgb, pred_2, YELLOW, thickness)
    return rgb


def crop_box(*masks, margin=25, shape=None):
    """
    Bounding box (r0, r1, c0, c1) around all given masks plus a margin, for zoomed figures.
    Falls back to the whole image when every mask is empty.
    """
    any_mask = np.zeros(shape if shape is not None else masks[0].shape, bool)
    for m in masks:
        if m is not None:
            any_mask |= np.asarray(m).astype(bool)
    if not any_mask.any():
        h, w = any_mask.shape
        return 0, h, 0, w
    rows = np.nonzero(any_mask.any(axis=1))[0]
    cols = np.nonzero(any_mask.any(axis=0))[0]
    h, w = any_mask.shape
    return (max(rows[0] - margin, 0), min(rows[-1] + margin + 1, h),
            max(cols[0] - margin, 0), min(cols[-1] + margin + 1, w))
