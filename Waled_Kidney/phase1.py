"""Phase 1. Enhance the original 16-bit images and compare the filters."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import matplotlib
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

from kidney_io import OUTPUTS, SPLITS, export_results, get_cases, load_folder, read_png, write_png

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHODS = ['normalized', 'mean', 'diffusion', 'he', 'clahe', 'lowpass']
FINAL_METHOD = 'diffusion'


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
clahe_filter = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)


def histogram_equalization(im):
    return cv2.equalizeHist(im)


def clahe(im):
    return clahe_filter.apply(im)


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


def process_cases(split, cases, dataset, work):
    records = []
    for path in cases[split]:
        raw = read_png(path)
        mask = read_png(dataset / split / 'Masks' / path.name)
        if raw.dtype != np.uint16 or raw.shape != mask.shape:
            raise ValueError(f"Check 16-bit input and mask dimensions for {path.name}")
        im = normalize(raw)

        results = {
            'normalized': im,
            'mean': mean_filter(im),
            'diffusion': anisotropic_diffusion(im),
            'he': histogram_equalization(im),
            'clahe': clahe(im),
            'lowpass': gaussian_lowpass(im),
            'spectrum': spectrum(im)
        }
        results['final'] = results[FINAL_METHOD]

        for name, output in results.items():
            write_png(work / split / name / path.name, output)

        for name in METHODS:
            psnr, cnr = evaluate(results[name], im, mask)
            records.append({'case_id': path.stem, 'split': split,
                            'method': name, 'PSNR': psnr, 'CNR': cnr})
    return pd.DataFrame(records)


def save_comparisons(cases, work):
    panels = [('normalized', 'Normalized 8-bit'), ('mean', 'Mean Filter'),
              ('diffusion', 'Anisotropic Diffusion'), ('he', 'Histogram Equalization'),
              ('clahe', 'CLAHE'), ('spectrum', 'Log-Magnitude Spectrum'),
              ('lowpass', 'Gaussian Low-Pass Filter'), ('final', 'Final Enhanced Image')]

    for split in SPLITS:
        for path in cases[split]:
            fig, axes = plt.subplots(2, 4, figsize=(14, 7))
            fig.suptitle(f'{split} | {path.stem}')
            for ax, (folder, title) in zip(axes.flat, panels):
                im = read_png(work / split / folder / path.name)
                ax.imshow(im, cmap='gray', vmin=0, vmax=255)
                ax.set_title(title)
                ax.axis('off')
            plt.tight_layout()
            fig.savefig(work / split / 'comparisons' / path.name, dpi=100)
            plt.close(fig)


def main():
    OUTPUTS.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUTS) as scratch:
        dataset = load_folder("Kidney_Dataset", scratch)
        cases = get_cases(dataset)
        work = Path(scratch) / "Phase1_Results"
        for split in SPLITS:
            for folder in METHODS + ["spectrum", "final", "comparisons"]:
                (work / split / folder).mkdir(parents=True, exist_ok=True)

        train_metrics = process_cases('Training', cases, dataset, work)
        test_metrics = process_cases('Testing', cases, dataset, work)
        metrics = pd.concat([train_metrics, test_metrics], ignore_index=True)
        summary = metrics.groupby(['split', 'method'])[['PSNR', 'CNR']].mean()
        print(summary.round(4))
        print('Final enhancement method:', FINAL_METHOD)
        save_comparisons(cases, work)
        metrics.to_csv(work / 'metrics_all_cases.csv', index=False)
        summary.to_csv(work / 'metrics_summary.csv')
        (work / 'chosen_method.txt').write_text('Anisotropic Diffusion')
        (work / 'parameters.txt').write_text(
            f'Percentiles: {LOWER_PERCENTILE}, {UPPER_PERCENTILE}\n'
            f'Mean size: {MEAN_SIZE}\nIterations: {ITERATIONS}\nKappa: {KAPPA}\n'
            f'Time step: {TIME_STEP}\nCLAHE: {CLAHE_CLIP}, {CLAHE_GRID}\n'
            f'Gaussian low-pass cutoff: {CUTOFF}\n')

        export_results(work)


if __name__ == "__main__":
    main()
