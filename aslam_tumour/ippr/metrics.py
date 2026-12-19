"""
metrics.py
Phase 1 validation measures.

  PSNR  - how close an output is to a reference image (dB, higher = closer)
  CNR   - how well the tumour stands out from the tissue around it (higher = clearer)
  Edge strength - average gradient on the true tumour boundary (higher = sharper edge kept)

The ground-truth mask is used ONLY here, to say where the tumour and its surroundings are.
The enhancement algorithms never see it.
"""
import cv2
import numpy as np
from scipy import ndimage


def psnr(reference, test, peak=255.0):
    """PSNR = 10 log10(peak^2 / MSE). Identical images give infinity, reported as 99 dB."""
    mse = np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2)
    if mse == 0:
        return 99.0
    return float(10 * np.log10(peak ** 2 / mse))


def background_ring(organ_mask, body, inner=3, outer=15):
    """
    Tissue surrounding the organ: pixels between `inner` and `outer` pixels outside its boundary,
    restricted to the body (so air is excluded). This is the 'surrounding background' for CNR.
    """
    st = ndimage.generate_binary_structure(2, 1)
    near = ndimage.binary_dilation(organ_mask, st, iterations=inner)
    far = ndimage.binary_dilation(organ_mask, st, iterations=outer)
    return far & ~near & body


def cnr(img, organ_mask, bg_mask):
    """CNR = |mean(organ) - mean(background)| / std(background)."""
    org = img[organ_mask].astype(np.float64)
    bg = img[bg_mask].astype(np.float64)
    if org.size == 0 or bg.size == 0:
        return np.nan
    return float(abs(org.mean() - bg.mean()) / (bg.std() + 1e-8))


def interior_mask(region, erode=3):
    """The region shrunk by a few pixels: its fairly uniform inside, where variation is mostly noise."""
    return ndimage.binary_erosion(region, iterations=erode)


def noise_std(img, region):
    """Standard deviation of grey levels inside a uniform region = how much noise is left."""
    vals = img[region].astype(np.float64)
    return float(vals.std()) if vals.size > 10 else np.nan


def cnr_interior(img, organ_mask, bg_mask, region):
    """
    Variant of CNR that divides by the noise inside the tumour interior instead of by the spread of
    the surrounding ring (which mixes kidney, fat, muscle and liver, so mostly measures anatomy).
    """
    n = noise_std(img, region)
    if not n or np.isnan(n):
        return np.nan
    return float(abs(img[organ_mask].mean() - img[bg_mask].mean()) / (n + 1e-8))


def edge_strength(img, organ_mask):
    """
    Mean Sobel gradient magnitude on the ground-truth boundary pixels.
    Blurring filters lower this number; edge-preserving filters should keep it close to the original.
    """
    boundary = organ_mask & ~ndimage.binary_erosion(organ_mask)
    f = img.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return float(mag[boundary].mean()) if boundary.any() else np.nan


def add_gaussian_noise(img, sigma=10.0, seed=0):
    """Add synthetic noise with a fixed seed, for the controlled denoising test."""
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)
