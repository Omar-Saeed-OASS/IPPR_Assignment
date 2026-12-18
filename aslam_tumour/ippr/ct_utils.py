"""
ct_utils.py
Shared helpers for loading KiTS23 cases and turning raw CT values into images.

Every other script imports from here, so the whole team uses the same loader
and the same normalisation. Following the lecturer's rule, nothing here uses Hounsfield-unit
values: the raw slice is treated as an image with an arbitrary intensity scale.
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

# KiTS23 label values in segmentation.nii.gz
LABEL_KIDNEY = 1   # healthy kidney tissue only
LABEL_TUMOUR = 2
LABEL_CYST = 3

# Default clipping percentiles for normalise_slice (chosen on the dev slices, see run_phase1 --sweep).
# They are percentiles of the slice's own body pixels, NOT Hounsfield-unit values: the lecturer's
# rule is that no step may use or depend on HU, so every limit is worked out from the image itself.
DEFAULT_CLIP_PERCENTILES = (5.0, 99.0)


def sweep_subset(manifest, per_case=1, seed=2026):
    """
    Training slices used by the parameter sweeps: per_case slices from every training case,
    picked at random with a fixed seed. One slice per patient keeps a 40-patient sweep fast
    while still covering every training patient; the values it picks are then checked on all
    training slices. Test slices are never included.
    """
    train = manifest[manifest.split == "train"]
    # A plain loop rather than groupby().apply(): newer pandas drops the "case" column inside
    # apply, which broke the Phase 2 sweep. The slices picked are the same as before.
    return pd.concat([g.sample(min(per_case, len(g)), random_state=seed)
                      for _, g in train.groupby("case")])


def case_id(case_num: int) -> str:
    """40 -> 'case_00040' (the folder name KiTS23 uses)."""
    return f"case_{case_num:05d}"


def load_case(dataset_dir, case_num):
    """
    Load one KiTS23 case.

    Returns
    -------
    raw     : float32 array (slices, H, W), raw scanner intensities (stored as HU in KiTS23, never used as such)
    seg     : uint8 array (slices, H, W), ground-truth labels 0/1/2/3
    spacing : (slice thickness, row spacing, col spacing) in mm
    """
    folder = Path(dataset_dir) / case_id(case_num)
    img_nii = nib.load(str(folder / "imaging.nii.gz"))
    seg_nii = nib.load(str(folder / "segmentation.nii.gz"))
    raw = np.asarray(img_nii.dataobj, dtype=np.float32)
    seg = np.asarray(seg_nii.dataobj).astype(np.uint8)
    if raw.shape != seg.shape:
        raise ValueError(f"{case_id(case_num)}: image {raw.shape} and mask {seg.shape} differ")
    spacing = tuple(float(s) for s in img_nii.header.get_zooms())
    return raw, seg, spacing


def body_mask(raw):
    """
    Mask of the patient's body, found from the slice's own intensities (no HU threshold).

    1. Ignore padding: some scans fill the area outside the scanner's field of view with one
       constant value (the slice minimum). Those pixels are left out of the threshold search,
       otherwise Otsu could split "padding" from "air" instead of "air" from "body".
    2. Otsu's threshold on the remaining pixels separates the two big groups: air and body.
    3. Keep the largest connected blob (drops the CT table and stray objects) and fill its holes
       (bowel gas and lungs are inside the body but as dark as air).
    """
    from scipy import ndimage
    from skimage.filters import threshold_otsu
    f = raw.astype(np.float32)
    valid = f > f.min()
    t = threshold_otsu(f[valid]) if valid.any() else f.min()
    mask = f > t
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    biggest = labels == (int(np.argmax(sizes)) + 1)
    return ndimage.binary_fill_holes(biggest)


def normalise_slice(raw, body=None, percentiles=DEFAULT_CLIP_PERCENTILES):
    """
    Phase 1, step 1: intensity clipping + 8-bit normalisation, with no Hounsfield-unit constants.

    1. Find the body (body_mask above) so that air and padding do not drive the limits.
    2. Clip at the p_low and p_high percentiles of the body's own pixel values
       (the "clipped array" in the brief). p_low sits inside fat, p_high near the brightest
       soft tissue, so bone and contrast-filled vessels saturate and soft tissue gets the grey range.
    3. Linearly rescale that range to 0..255:

        I_8bit = 255 * (clip(f) - f_low) / (f_high - f_low)

    Because the limits come from each slice, the same code works on any linear intensity
    scale, not only on HU-calibrated scans.
    """
    f = raw.astype(np.float32)
    if body is None:
        body = body_mask(f)
    lo, hi = np.percentile(f[body], percentiles)
    scaled = (np.clip(f, lo, hi) - lo) / (hi - lo + 1e-8) * 255.0
    return np.round(scaled).astype(np.uint8)
