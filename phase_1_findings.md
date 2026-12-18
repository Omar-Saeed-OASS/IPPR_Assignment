# Phase 1 findings (target organ: healthy kidney)

Main run: `extracted_slices/images_png/` (training split: 42 slices from 42 patients, KiTS23 cases `[start-end]`, one axial slice per patient selected for clear healthy kidney cross-section). Code: `phase_1_process()` in `kidney_omar.py` (standalone experiments and visualisations in `[phase1_notebook.ipynb]`).

The 18 held-out test patients (`[test case range]`) were not used for parameter tuning. They pass through the locked `phase_1_process()` pipeline unchanged for downstream segmentation and classification.

## Methods and parameters

| Step | Method | Settings compared |
|---|---|---|
| Normalisation | HU-free body-masked normalisation: Otsu air/body separation, clip body pixels at P2–P98, scale to 0–255 (`uint8`); no HU window | P2–P98 on body pixels (chosen) |
| Spatial filtering | adaptive local noise reduction (Gonzalez & Woods, Ch. 5.3.3; noise variance = median of non-zero local variances) | 5 × 5 window (chosen) |
| | bilateral filter | `d=7` / `9`, `sigmaColor=40`, `sigmaSpace=40` |
| | Gaussian filter | `[kernel / sigma settings tested]` |
| | median filter | `[kernel sizes tested]` |
| Contrast | histogram equalisation (HE) | global |
| | CLAHE | `clipLimit=1` with `3 × 3` tiles (chosen); alternatives `clipLimit=1.5 / 2.0`, `5 × 5` tiles |
| Frequency domain | 2D DFT log-magnitude spectrum; 2D Butterworth low-pass filter (BLPF) | cut-off `D0=100`, order `n=2` (chosen); alternatives `[e.g., D0=55]` |

**Selection rule:** preserve renal boundary sharpness and anatomical fidelity (high PSNR relative to the normalised input) while improving kidney-to-background contrast (positive ΔCNR) and reducing intra-organ speckle ahead of Phase 2 Scharr gradient and Marker-Controlled Watershed segmentation.

**Selected pipeline (`phase_1_process`):** sequential three-stage enhancement — **Adaptive Local Noise Reduction (5 × 5)** → **CLAHE (`clipLimit=1`, `3 × 3` tiles)** → **2D BLPF (`D0=100`, `n=2`)** with min-max scaling to 0–255 `uint8`. Its output is passed directly into `phase_2_process()`.

## Measures (all on the healthy kidney; ground truth used for measurement only)

- **CNR:** `|mean kidney − mean background| / std background`.
  - Healthy kidney = KiTS23 label 1.
  - Background = surrounding non-kidney abdominal soft tissue inside the body mask.
- **ΔCNR:** CNR of the enhanced output minus CNR of the normalised `uint8` input slice.
  - "Improved" = share of slices with ΔCNR > 0.
- **PSNR:** `10 log10(255² / MSE)` (`cv2.PSNR`), referenced against the normalised `uint8` input slice, measuring structural distortion introduced by enhancement.
- **Summary statistic:** `[Report mean ± std and/or median — note here if inter-patient CNR spread makes median preferable]`.

## Results on the `[N]` training slices

| Method | Mean PSNR (dB) | Mean / Median CNR | ΔCNR | Improved |
|---|---|---|---|---|
| Normalised `uint8` slice (P2–P98) | reference | `[TBD]` | – | – |
| Gaussian filter `[size]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]%` |
| Median filter `[size]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]%` |
| Bilateral filter (`d=7, σ=40`) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]%` |
| Adaptive local noise reduction (`5 × 5`) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]%` |
| Global HE | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]%` |
| CLAHE (`clipLimit=1`, `3 × 3` tiles) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]%` |
| 2D BLPF (`D0=100`, `n=2`) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]%` |
| **Combined pipeline: Adaptive (`5×5`) + CLAHE (`1, 3×3`) + BLPF (`D0=100, n=2`) (selected)** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]%`** |

Per-slice metrics are logged in `[phase1_metrics.csv / notebook output]`.

## Conclusions

1. **Adaptive local noise reduction vs. fixed-kernel smoothing.**
   - Unlike Gaussian or box smoothing, the 5 × 5 adaptive local filter weights smoothing by the ratio of estimated global noise variance to local window variance. Flat homogeneous tissue is smoothed strongly, while high-variance renal capsules keep sharp edges for Phase 2 gradient computation.
   - `[Add comparison against bilateral/median/Gaussian once exact PSNR and CNR win counts are plugged in, e.g., "beats X on Y of N slices."]`.
2. **CLAHE vs. global HE.**
   - Global HE stretches intensities across the full abdominal histogram, amplifying background soft-tissue and fat variance alongside the kidney and dropping PSNR sharply.
   - Conservative CLAHE (`clipLimit=1`, `3 × 3` tiles) lifts local parenchymal contrast without over-enhancing background noise or creating harsh tile boundaries.
3. **2D Butterworth low-pass filter (BLPF).**
   - Applying a second-order BLPF (`D0=100`, `n=2`) in the 2D DFT domain suppresses residual high-frequency speckle introduced after contrast enhancement.
   - Because the Butterworth transfer function rolls off smoothly rather than truncating abruptly like an ideal low-pass filter, it avoids ringing artifacts along bright ribs, spine, and kidney margins.
4. **Sequential pipeline synergy.**
   - Denoising before CLAHE prevents contrast amplification from boosting raw CT quantum noise, and following CLAHE with a mild BLPF produces a smooth topographic gradient surface (`cv2.Scharr`) that reduces watershed over-segmentation in Phase 2.
5. **HU-free normalisation.**
   - Separating patient body pixels from background air via Otsu thresholding before P2–P98 clipping removes dependence on scanner-specific Hounsfield Unit windows while preventing extreme bone or air intensities from compressing soft-tissue dynamic range.

## Limitations

- **Contrast-phase variability across patients.** KiTS23 includes scans at varying IV-contrast phases (from bright corticomedullary enhancement to near-isodense parenchyma), creating wide inter-patient CNR variance that outweighs modest filter gains.
- **Noisy PSNR reference.** Because PSNR is computed against the raw normalised `uint8` CT slice (which still contains acquisition noise), legitimate denoising inherently lowers PSNR; the metric tracks fidelity to the input rather than closeness to a noise-free ground truth.
- **Heterogeneous background region.** The surrounding abdominal soft-tissue mask mixes fat, muscle, bowel, liver, and spleen, so background standard deviation reflects patient anatomy as well as filter noise suppression.
- **Tuning on the training slices.** Phase 1 settings were evaluated on the training split rather than a separate Phase 1 validation holdout, though the 18 test patients remain strictly unseen for Phase 2–4 evaluation.
- **Slice selection bias.** Each patient is represented by a single well-formed axial kidney slice, so performance on extreme upper/lower renal poles (smaller cross-sections with partial-volume blur) is not directly captured by Phase 1 metrics.

