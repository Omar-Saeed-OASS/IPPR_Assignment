"""Phase 1. Apply the enhancement selected on the training split."""

import cv2
import numpy as np
from scipy.ndimage import binary_dilation


LOWER_PERCENTILE, UPPER_PERCENTILE = 10, 99


def normalize(raw):
    h, w = raw.shape
    center = raw[h//4:3*h//4, w//5:4*w//5]
    lo, hi = np.percentile(center, [LOWER_PERCENTILE, UPPER_PERCENTILE])
    if hi <= lo:
        lo, hi = raw.min(), raw.max()
    scaled = (raw.astype(np.float32) - lo) / max(float(hi-lo), 1)
    return np.uint8(np.rint(np.clip(scaled, 0, 1) * 255))


MEAN_SIZE = 3


def mean_filter(im):
    return cv2.blur(im, (MEAN_SIZE, MEAN_SIZE))


ITERATIONS = 10
KAPPA = 15.0
TIME_STEP = 0.20


def anisotropic_diffusion(im):
    u = im.astype(np.float32)
    for _ in range(ITERATIONS):
        p = np.pad(u, 1, mode='edge')
        gradients = [p[:-2, 1:-1]-u, p[2:, 1:-1]-u,
                     p[1:-1, :-2]-u, p[1:-1, 2:]-u]
        u += TIME_STEP * sum(d * np.exp(-(d/KAPPA)**2) for d in gradients)
    return np.uint8(np.rint(np.clip(u, 0, 255)))


CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)


def histogram_equalization(im):
    return cv2.equalizeHist(im)


def clahe(im):
    return cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID).apply(im)


def dft(im):
    return np.fft.fftshift(np.fft.fft2(im))


def spectrum(im):
    log_magnitude = np.log1p(np.abs(dft(im)))
    return cv2.normalize(log_magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


CUTOFF = 60.0


def gaussian_lowpass(im):
    h, w = im.shape
    y, x = np.ogrid[:h, :w]
    distance_sq = (y-h//2)**2 + (x-w//2)**2
    transfer = np.exp(-distance_sq / (2*CUTOFF**2))
    filtered = np.fft.ifft2(np.fft.ifftshift(dft(im)*transfer)).real
    return np.uint8(np.rint(np.clip(filtered, 0, 255)))


def evaluate(im, ref, mask):
    kidney = mask == 1
    background = binary_dilation(mask > 0, iterations=12) & (mask == 0)
    if not kidney.any() or not background.any():
        raise ValueError('Empty CNR region')
    a, b = im[kidney].astype(float), im[background].astype(float)
    cnr = abs(a.mean()-b.mean()) / np.sqrt(a.var()+b.var()+1e-12)
    psnr = np.inf if np.array_equal(im, ref) else cv2.PSNR(ref, im)
    return psnr, cnr


def enhance(raw_ct):
    """Accept raw 16-bit slices or an already normalized 8-bit slice."""
    image = raw_ct if raw_ct.dtype == np.uint8 else normalize(raw_ct)
    return anisotropic_diffusion(image)


def compare_filters(raw_ct, kidney_labels):
    """Optional report comparisons. The reference only enters the quality metrics."""
    image = raw_ct if raw_ct.dtype == np.uint8 else normalize(raw_ct)
    images = {
        "normalized": image,
        "mean": mean_filter(image),
        "diffusion": anisotropic_diffusion(image),
        "he": histogram_equalization(image),
        "clahe": clahe(image),
        "lowpass": gaussian_lowpass(image),
    }
    metrics = {}
    for name, output in images.items():
        psnr, cnr = evaluate(output, image, kidney_labels)
        metrics[name] = {"PSNR": float(psnr), "CNR": float(cnr)}
    images["spectrum"] = spectrum(image)
    return images, metrics
