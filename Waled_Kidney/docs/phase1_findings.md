# Phase 1 — Image Enhancement

## Objective

Enhance the kidney structures in the 16-bit axial CT slices while reducing noise and preserving useful boundaries. This stage uses stored grayscale pixel values without HU conversion or HU-based thresholds.

## Normalization

The lower and upper intensity limits are the 10th and 99th percentiles of a central rectangular area of the image. This area covers approximately the middle 50% of the image height and 60% of its width. No reference mask is used.

For pixel intensity I and percentile limits L and U, the output is

```text
I8 = round(255 × clip((I - L) / max(U - L, 1), 0, 1))
```

If the percentile range collapses, the global minimum and maximum are used. The result is an 8-bit grayscale image. The pipeline accepts an already normalized 8-bit image without repeating this conversion.

## Methods and parameters

| Method | Parameters | Purpose |
|---|---|---|
| Box (mean) filter | 3 × 3 kernel | Reduce local noise by averaging |
| Anisotropic diffusion | 10 iterations, kappa = 15, time step = 0.20 | Smooth similar neighboring intensities while preserving stronger edges |
| Histogram equalization | Standard grayscale equalization | Redistribute intensity values |
| CLAHE | Clip limit 2.0, tile grid 8 × 8 | Improve local contrast |
| DFT and log spectrum | Centered 2D Fourier transform | Visualize frequency content |
| Gaussian low-pass filter | Cutoff parameter 60 frequency bins | Suppress high-frequency components |

Anisotropic diffusion uses differences with the four adjacent pixels. The conduction weight is exp(-(difference/kappa)^2), which reduces smoothing across large intensity changes. The Gaussian low-pass operation multiplies the centered Fourier spectrum by exp(-D^2/(2 × 60^2)), then reconstructs the image through the inverse transform.

## Experimental results

PSNR is measured against the unfiltered, normalized 8-bit image. CNR measures the intensity separation between the reference kidney and nearby background, using their mean intensities and variances. Reference labels enter this evaluation only.

| Method | Training PSNR (dB) | Training CNR | Testing PSNR (dB) | Testing CNR |
|---|---:|---:|---:|---:|
| Normalized input | ∞ | 1.9308 | ∞ | 1.8332 |
| Mean filter | 31.6542 | 2.0750 | 31.5574 | 1.9794 |
| Anisotropic diffusion | 33.6979 | 2.0286 | 33.9265 | 1.9445 |
| Histogram equalization | 13.4469 | 1.8258 | 14.3968 | 1.7640 |
| CLAHE | 19.2568 | 1.8620 | 19.9154 | 1.7694 |
| Gaussian low-pass | 29.0485 | 2.1285 | 28.8046 | 2.0201 |

## Selected method

Anisotropic diffusion is the fixed enhancement method used in the kidney pipeline. Among the filtered outputs, it produces the highest mean PSNR in both splits and improves CNR over the normalized input. It provides a useful balance between intensity preservation and contrast for the following segmentation stage. The mean and frequency filters achieve higher CNR, so the selection is a trade-off rather than a maximum of every metric.

The runtime function `phase1.enhance(raw_ct)` returns the selected enhanced image directly to Phase 2. The other methods remain accessible through `phase1.compare_filters(raw_ct, kidney_labels)` for comparison.

## Limitations

Percentile normalization depends on the image content, and a central sampling area may be less representative for unusual framing. PSNR compares against the normalized input, so it does not establish fidelity to a noise-free target. The implemented frequency filter is Gaussian low-pass. The final selection of filters should be confirmed against the lecturer's assigned algorithm list.
