"""
tumour_segmentation.py
Phase 2 (tumour target, from 16 Dec 2026): classical segmentation of the renal TUMOUR on one
axial CT slice. Aslam's target organ is the tumour (KiTS23 label 2).

Approach
  The tumour is searched for directly, as a large, compact soft-tissue mass. The whole body is
  searched: no region of interest is set in advance (the lecturer ruled out automatic ROIs,
  18 Dec 2026). Position only enters as one term of the blob score (distance from the renal
  fossa beside the spine). Measured on training slices (labels used for this analysis only, never by
  the algorithm):
  - tumours are darker than the enhancing renal tissue around them on 90% of slices
  - brighter than fat (2% of tumour pixels below the body's Otsu fat/soft-tissue cut)
  - fairly uniform inside (median within-tumour std 18 grey levels)

Pipeline for one slice (both strategies share steps 1 and 4; step 2 is used by A only)
  1. prepare_slice (segmentation.py): body mask, spine, body width
  2. tissue_cuts: fat cut (Otsu on the body) and bright cut (90th percentile of soft tissue)
  3. candidate mask
       A  adaptive thresholding: soft tissue brighter than its local surroundings
          (I > local mean + c x local std), between the two cuts
       B  k-means clustering: the body's grey levels split into k clusters; the middle
          clusters (not fat, not enhancing tissue) are the candidates
  4. select_tumour (shared): opening with a disc to cut thin bridges to neighbouring organs,
     then each blob anywhere in the body is tested (size, compactness, body-wall contact) and
     scored (size, compactness, distance from the renal fossa, contact with bright enhancing
     tissue); the best one is the tumour. Closing + hole filling finish it.

Rules followed (same as segmentation.py): no HU values or fixed intensity constants, no
Multi-Otsu, no watershed, ground truth never an input, all sizes in mm.

References
  Lloyd, S. (1982). Least squares quantization in PCM. IEEE Transactions on Information
  Theory, 28(2), 129-137. https://doi.org/10.1109/TIT.1982.1056489
  MacQueen, J. (1967). Some methods for classification and analysis of multivariate
  observations. In Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and
  Probability (Vol. 1, pp. 281-297). University of California Press.
  Sauvola, J., & Pietikainen, M. (2000). Adaptive document image binarization. Pattern
  Recognition, 33(2), 225-236. https://doi.org/10.1016/S0031-3203(99)00055-2
"""
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops

from ippr.segmentation import (closing, dilate, disk_se,
                               erode, fill_holes, local_mean, mm_to_px, opening,
                               prepare_slice)


# --------------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------------

def local_std(img, body, block_px, mean=None):
    """Gaussian-weighted local standard deviation over body pixels (same weighting as local_mean)."""
    if mean is None:
        mean = local_mean(img, body, block_px)
    sq = local_mean(img.astype(np.float32) ** 2, body, block_px)
    return np.sqrt(np.maximum(sq - mean ** 2, 0.0))


def soft_tissue_cut(img, body):
    """
    Fat / soft-tissue boundary for this slice: Otsu's threshold on the body's pixels.
    Inside the body the two largest grey-level groups are fat and soft tissue (air is outside the
    body mask; bone is a small group), so Otsu falls between them.
    """
    return threshold_otsu(img[body])


def tissue_cuts(img, prep, pixel_mm, p):
    """
    Two grey-level cuts for this slice, both taken from the slice's own pixels (no fixed values):
      fat_cut    Otsu's threshold on the body's pixels: fat below, soft tissue above
      bright_cut the p["upper_pct"] percentile of the body's soft-tissue pixels (those above
                 fat_cut): strongly enhancing tissue (renal cortex, vessels, contrast in bowel)
                 lies above it
    Choice of bright_cut, compared on the training slices only (share of tumour pixels kept
    between the two cuts / share of other enhancing renal tissue removed):
      Otsu inside a search window     0.56 / 0.58   (unstable: on slices with a big tumour Otsu
                                                     splits tumour from muscle instead)
      Otsu on all soft tissue         0.77 / 0.35
      85th / 90th / 95th percentile   0.80 / 0.57,  0.88 / 0.37,  0.91 / 0.06
    Tumour and enhancing renal tissue overlap in grey level, so no single cut separates them;
    the percentile is tuned with the rest of the parameters.
    """
    body = prep["body"]
    fat_cut = threshold_otsu(img[body])
    soft = img[body & (img > fat_cut)]
    bright_cut = np.percentile(soft, p["upper_pct"]) if soft.size else 255
    return fat_cut, bright_cut


def blob_stats(comp, img, prep, bright, pixel_mm):
    """Measurements used to test and score one candidate blob."""
    reg = regionprops(comp.astype(np.uint8))[0]
    sy, sx = prep["spine_centre"]
    cy, cx = reg.centroid
    ring = dilate(comp, disk_se(mm_to_px(4, pixel_mm))) & ~comp
    return {
        "area_mm2": reg.area * pixel_mm ** 2,
        "solidity": reg.solidity,
        "eccentricity": reg.eccentricity,
        "dx_mm": abs(cx - sx) * pixel_mm,
        "dy_mm": (cy - sy) * pixel_mm,
        "mean": float(img[comp].mean()),
        # share of the blob's 4 mm surrounding ring that is strongly enhancing tissue: a renal
        # tumour grows out of the kidney, so part of its rim usually touches bright enhancing tissue
        "bright_contact": float((ring & bright).sum() / max(ring.sum(), 1)),
        "outer_edge": float((comp & prep["body_edge"]).sum() / max(comp.sum(), 1)),
    }


def select_tumour(cand, img, prep, bright, pixel_mm, p):
    """
    Pick the tumour among the candidate blobs.

    1. Opening with a disc of p["open_mm"] cuts thin bridges to liver, spleen, bowel and muscle.
       Tumours on these slices are large and compact, so they survive it.
    2. Tests: area p["min_area_mm2"]..p["max_area_mm2"]; solidity >= p["min_solidity"];
       eccentricity <= p["max_eccentricity"]; at most
       p["max_outer_edge"] of the blob on the band just inside the skin (body wall, liver edge).
    3. Score = p["w_size"] x area / max_area + p["w_solid"] x solidity
               + p["w_contact"] x bright_contact - p["w_dx"] x |dx - expected dx| / half-width
                 - p["w_dy"] x |dy - p["expect_dy_mm"]| / half-width
                 + p["w_round"] x (1 - eccentricity)
       The expected position is p["expect_dx_frac"] x the body half-width to the side of the
       spine and p["expect_dy_mm"] in front of / behind its centre (the renal fossa; on the
       training slices tumour centres lie 0.43 x half-width out and about 31 mm in front of the
       spine centre). Tumours are rounder than the liver edge or a bowel loop, hence w_round.
       All weights are set on the training cases.
    Returns (tumour mask, stats of the chosen blob or None).
    """
    before = cand
    cand = opening(cand, disk_se(mm_to_px(p["open_mm"], pixel_mm)))
    hw = prep["half_width_mm"]
    lab = label(cand)
    best, best_score, best_stats = None, -np.inf, None
    for reg in regionprops(lab):
        if reg.area * pixel_mm ** 2 < p["min_area_mm2"]:
            continue
        comp = lab == reg.label
        s = blob_stats(comp, img, prep, bright, pixel_mm)
        # body-wall contact is measured on the blob before opening (the opening pulls it away
        # from the wall): candidate pixels within open_mm of the blob
        full = before & dilate(comp, disk_se(mm_to_px(p["open_mm"], pixel_mm)))
        s["outer_edge"] = float((full & prep["body_edge"]).sum() / max(full.sum(), 1))
        if not (s["area_mm2"] <= p["max_area_mm2"] and s["solidity"] >= p["min_solidity"]
                and s["eccentricity"] <= p["max_eccentricity"]
                and s["outer_edge"] <= p["max_outer_edge"]):
            continue
        score = (p["w_size"] * min(s["area_mm2"] / p["max_area_mm2"], 1.0)
                 + p["w_solid"] * s["solidity"] + p["w_contact"] * s["bright_contact"]
                 - p["w_dx"] * abs(s["dx_mm"] - p["expect_dx_frac"] * hw) / hw
                 - p.get("w_dy", 0.0) * abs(s["dy_mm"] - p.get("expect_dy_mm", 0.0)) / hw
                 + p.get("w_round", 0.0) * (1.0 - s["eccentricity"]))
        if score > best_score:
            best, best_score, best_stats = comp, score, s
    if best is None:
        return np.zeros(img.shape, bool), None
    if p.get("restore_mm", 0) > 0:
        # Give back the outline the opening shaved off: candidate pixels within restore_mm of
        # the chosen blob (a conditional dilation, i.e. one bounded step of morphological
        # reconstruction). The bound keeps the bridges to neighbouring organs cut.
        grown = before & dilate(best, disk_se(mm_to_px(p["restore_mm"], pixel_mm)))
        lab2 = label(grown)
        keep = np.unique(lab2[best & (lab2 > 0)])
        best = np.isin(lab2, keep[keep > 0]) | best
    return best, best_stats


def finish_tumour(mask, prep, pixel_mm, p):
    """Closing with a disc and hole filling: a tumour is one solid mass (necrotic centre included)."""
    if not mask.any():
        return mask
    mask = closing(mask, disk_se(mm_to_px(p["close_mm"], pixel_mm)))
    return fill_holes(mask) & prep["body"] & ~prep["spine"]


def add_body_edge(prep, pixel_mm, p):
    """Band just inside the skin; a blob lying mostly on it is body wall, not tumour."""
    body = prep["body"]
    prep["body_edge"] = body & ~erode(body, disk_se(mm_to_px(p["skin_mm"], pixel_mm)))
    return prep


# --------------------------------------------------------------------------------------------
# Strategy A: adaptive thresholding
# --------------------------------------------------------------------------------------------

def tumour_adaptive(img, prep, pixel_mm, p):
    """
    Strategy A: adaptive local thresholding for the tumour.

    Lower bound (adaptive, Sauvola-style):
        I(x, y) > local_mean(x, y) + c * local_std(x, y)
    with the local mean and std over a p["block_mm"] neighbourhood of body pixels. In the
    renal fossa that neighbourhood is mostly fat, so soft tissue stands out from it even when the
    scan as a whole is brighter or darker; the slice's fat cut is applied as well.
    Upper bound: the slice's bright cut (percentile, see tissue_cuts), which removes enhancing
    renal cortex, vessels and contrast-filled bowel. The tumour is the large compact mid-grey mass
    left in the renal fossa; the shared selection picks it and closing + hole filling make it solid.
    """
    body = prep["body"]
    block = mm_to_px(p["block_mm"], pixel_mm)
    mean = local_mean(img, body, block)
    std = local_std(img, body, block, mean)
    fat_cut, bright_cut = tissue_cuts(img, prep, pixel_mm, p)
    bright = body & (img > bright_cut)
    cand = (body & ~prep["spine"] & (img > fat_cut) & (img > mean + p["c"] * std)
            & (img <= bright_cut))
    blob, stats = select_tumour(cand, img, prep, bright, pixel_mm, p)
    return finish_tumour(blob, prep, pixel_mm, p), {"chosen": stats, "bright": bright}


# --------------------------------------------------------------------------------------------
# Strategy B: k-means clustering of the body's grey levels
# --------------------------------------------------------------------------------------------

def kmeans_grey_levels(values, k, seed=2026, max_samples=20000):
    """
    k-means (Lloyd, 1982; scikit-learn KMeans) on one slice's grey levels.
    A fixed-seed sample of at most max_samples pixels is clustered, which gives the same centres
    as the full set to within a grey level and keeps the run fast. Returns the k centres sorted
    from darkest to brightest.
    """
    from sklearn.cluster import KMeans
    x = values.astype(np.float64)
    if x.size > max_samples:
        x = np.random.default_rng(seed).choice(x, max_samples, replace=False)
    km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(x.reshape(-1, 1))
    return np.sort(km.cluster_centers_.ravel())


def tumour_kmeans(img, prep, pixel_mm, p):
    """
    Strategy B: k-means clustering of the body's grey levels (MacQueen, 1967; Lloyd, 1982).

    1. The body's pixels (spine excluded) are split into p["k"] grey-level clusters. The
       cluster centres come from the slice itself, so there is no fixed threshold.
    2. Every pixel joins its nearest centre (in one dimension the borders are the midpoints
       between neighbouring centres). Clusters are numbered from darkest to brightest.
    3. Candidate masses: the clusters left after removing the p["n_dark"] darkest (fat) and the
       p["n_bright"] brightest (enhancing renal cortex, vessels, contrast). The brightest
       clusters also give the "bright" mask used by the contact term of the blob score.
    4. The shared selection picks the most tumour-like blob; closing + hole filling finish it.
    Differs from Strategy A in how the candidate pixels are found: A compares each pixel with
    its local neighbourhood (adaptive threshold), B groups pixels by grey level over the whole
    body (clustering), with no Otsu or percentile cut.
    """
    body = prep["body"]
    tissue = body & ~prep["spine"]
    k = int(p["k"])
    centres = kmeans_grey_levels(img[tissue], k)
    cluster = np.digitize(img, (centres[:-1] + centres[1:]) / 2)   # 0 = darkest .. k-1 = brightest
    lo, hi = int(p["n_dark"]), k - int(p["n_bright"])
    cand = tissue & (cluster >= lo) & (cluster < hi)
    bright = body & (cluster >= hi)
    blob, stats = select_tumour(cand, img, prep, bright, pixel_mm, p)
    return finish_tumour(blob, prep, pixel_mm, p), {"chosen": stats, "bright": bright,
                                                      "centres": centres}


TUMOUR_STRATEGIES = {"A_adaptive": tumour_adaptive, "B_kmeans": tumour_kmeans}


def segment_tumour_slice(img, raw, pixel_mm, params, prep=None):
    """
    Run both strategies on one slice.
    img : smoothed 0-255 slice (Phase 1, anisotropic diffusion, before CLAHE)
    raw : raw slice, used only to find the body and spine (Otsu and a percentile, no HU values)
    Returns {strategy: {"tumour", "info"}} and the shared prep dict.
    """
    if prep is None:
        prep = prepare_slice(raw, pixel_mm, params["region"])
        add_body_edge(prep, pixel_mm, params["shared"])
    out = {}
    for name, fn in TUMOUR_STRATEGIES.items():
        p = {**params["shared"], **params[name]}
        tumour, info = fn(img, prep, pixel_mm, p)
        out[name] = {"tumour": tumour, "info": info}
    return out, prep
