"""
segmentation.py
Shared Phase 2 building blocks used by the tumour segmentation (ippr/tumour_segmentation.py):
  - a custom structuring element (disc) and binary morphology (erode, dilate, opening,
    closing, hole filling), with sizes given in millimetres
  - prepare_slice: body mask, spine and body width (the reference for where a tumour may lie)
  - local_mean: the local mean used by Strategy A's adaptive threshold
  - grow_region: seeded region growing (Strategy B; Adams & Bischof, 1994)

Rules followed everywhere in this file
- No Hounsfield-unit constants (lecturer's rule). Every intensity threshold is computed from the
  slice itself (Otsu, percentiles, local means, or mean + k*std of a region).
- No algorithm assigned to another team member is used, even as a helper step (no Multi-Otsu,
  no watershed).
- The ground-truth mask is never an input.
- Sizes are given in millimetres and converted to pixels with the slice's pixel spacing.

Image orientation (checked on the training slices): the patient's back is at the bottom of the
image, so "posterior" means larger row numbers. Renal tumours lie beside the spine, on either side.

Reference
  Adams, R., & Bischof, L. (1994). Seeded region growing. IEEE Transactions on Pattern Analysis
  and Machine Intelligence, 16(6), 641-647. https://doi.org/10.1109/34.295913
"""
import cv2
import numpy as np
from scipy import ndimage
from skimage.measure import label, regionprops

from ippr.ct_utils import body_mask


# --------------------------------------------------------------------------------------------
# Custom structuring elements (built by hand rather than taken from a library, so the shape is
# explicit and can be explained in the report)
# --------------------------------------------------------------------------------------------

def mm_to_px(mm, pixel_mm):
    """Convert a length in mm to a whole number of pixels (at least 1)."""
    return max(1, int(round(mm / pixel_mm)))


def disk_se(radius_px):
    """
    Disc-shaped structuring element: all (x, y) with x^2 + y^2 <= r^2.
    A disc treats every direction the same, which suits organs with no preferred orientation.
    """
    r = int(radius_px)
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype(np.uint8)


def erode(mask, se):
    return cv2.erode(mask.astype(np.uint8), se).astype(bool)


def dilate(mask, se):
    return cv2.dilate(mask.astype(np.uint8), se).astype(bool)


def opening(mask, se):
    """Erosion then dilation: removes thin bridges and specks smaller than the element."""
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, se).astype(bool)


def closing(mask, se):
    """Dilation then erosion: closes narrow gaps and dents smaller than the element."""
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, se).astype(bool)


def fill_holes(mask):
    """Fill enclosed background (e.g. the darker renal sinus / medulla inside the cortex)."""
    return ndimage.binary_fill_holes(mask)


# --------------------------------------------------------------------------------------------
# Body and spine (shared by both strategies)
# --------------------------------------------------------------------------------------------

def find_spine(raw, body, pixel_mm, p):
    """
    Locate the vertebra from the image itself.

    1. Bright pixels: raw values above the p["bone_percentile"] percentile of the body's own
       values. On contrast-enhanced scans this also holds enhancing organs and the aorta, so
       brightness alone cannot separate bone.
    2. Position decides: the vertebra is the largest bright blob whose centre lies in a central
       column band (p["spine_band"] x body width either side of the body's midline) and in the
       posterior half of the body.
    3. If nothing qualifies, fall back to a point on the midline at 75% of the body depth.

    Returns (spine mask, (row, col) of the spine centre, True if found / False if fallback).
    """
    bright = body & (raw > np.percentile(raw[body], p["bone_percentile"]))
    rows = np.nonzero(body.any(axis=1))[0]
    cols = np.nonzero(body.any(axis=0))[0]
    mid_col = (cols[0] + cols[-1]) / 2.0
    half_width = (cols[-1] - cols[0]) / 2.0
    mid_row = (rows[0] + rows[-1]) / 2.0

    lab = label(bright)
    best, best_area = None, 0
    min_area_px = p["spine_min_area_mm2"] / pixel_mm ** 2
    for reg in regionprops(lab):
        cy, cx = reg.centroid
        if (abs(cx - mid_col) < p["spine_band"] * half_width and cy > mid_row
                and reg.area > max(best_area, min_area_px)):
            best, best_area = reg, reg.area
    if best is None:
        centre = (rows[0] + 0.75 * (rows[-1] - rows[0]), mid_col)
        return np.zeros_like(body), centre, False
    spine = lab == best.label
    # Close and fill so the vertebral body is one solid block (the cancellous core is darker)
    spine = fill_holes(closing(spine, disk_se(mm_to_px(3, pixel_mm))))
    return spine, best.centroid, True


def prepare_slice(raw, pixel_mm, p):
    """
    What both tumour strategies share: the body mask, the spine and the body's half-width.
    The spine centre is the reference point for the tumour window (tumour_segmentation.py),
    and the half-width scales that window to the patient's size.
    """
    body = body_mask(raw)
    spine, (sy, sx), spine_found = find_spine(raw, body, pixel_mm, p)
    cols = np.nonzero(body.any(axis=0))[0]
    half_width_mm = (cols[-1] - cols[0]) / 2.0 * pixel_mm
    return {"body": body, "spine": spine, "spine_centre": (sy, sx), "spine_found": spine_found,
            "half_width_mm": half_width_mm}


# --------------------------------------------------------------------------------------------
# Strategy A helper: local mean for the adaptive threshold
# --------------------------------------------------------------------------------------------

def local_mean(img, body, block_px):
    """
    Gaussian-weighted local mean of the image, using body pixels only (normalised convolution):

        local_mean = G * (I . B) / G * B

    where G is a Gaussian whose +-3 sigma span is the block size and B is the body mask. Dividing
    by the blurred mask stops the black air outside the patient from dragging the mean down near
    the skin. Written out instead of calling a library adaptive-threshold function, so each step
    can be explained.
    """
    sigma = max(block_px / 6.0, 1.0)
    b = body.astype(np.float32)
    num = cv2.GaussianBlur(img.astype(np.float32) * b, (0, 0), sigma)
    den = cv2.GaussianBlur(b, (0, 0), sigma)
    return num / np.maximum(den, 1e-6)


def grow_region(img, seed, allowed, tol):
    """
    Seeded region growing, after Adams and Bischof (1994).

    The region starts as the seed. Every pixel touching the region (4-connected) waits in a
    priority queue ordered by delta = |I(pixel) - mean of the region|. The pixel with the smallest
    delta joins first, the region mean is updated, and its neighbours join the queue. Growing
    stops when the best remaining pixel differs from the region mean by more than tol, so the
    region spreads through similar tissue and halts where the intensity changes (the tumour edge).

    allowed limits where the region may go (body, away from the spine, near the seed), which
    stops it leaking along thin contacts into liver, spleen or muscle of similar brightness.
    """
    import heapq
    H, W = img.shape
    f = img.astype(np.float64)
    region = seed.copy()
    total, count = f[seed].sum(), int(seed.sum())
    queued = seed.copy()
    heap = []

    def push_neighbours(r, c, mean):
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and allowed[rr, cc] and not queued[rr, cc]:
                queued[rr, cc] = True
                heapq.heappush(heap, (abs(f[rr, cc] - mean), rr, cc))

    mean = total / count
    for r, c in zip(*np.nonzero(seed)):
        push_neighbours(r, c, mean)
    while heap:
        delta, r, c = heapq.heappop(heap)
        # delta was computed with the mean at push time; recompute with the current mean
        delta = abs(f[r, c] - mean)
        if delta > tol:
            # the mean drifts slowly, so a pixel this far off is very unlikely to fit later;
            # skipping it (rather than stopping) lets other, better-matching pixels still join
            continue
        region[r, c] = True
        total += f[r, c]
        count += 1
        mean = total / count
        push_neighbours(r, c, mean)
    return region
