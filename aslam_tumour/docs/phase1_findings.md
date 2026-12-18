# Phase 1 findings (Aslam, target organ: renal tumour)

Main run: Run 8 (`outputs_tumour_run8/phase1/results/`), 81 training slices (40 patients) and 18 test slices (10 patients). Code: `ippr/enhancement.py`, `ippr/metrics.py`, `scripts/run_phase1.py`.

## Methods and parameters

| Step | Method | Setting |
|---|---|---|
| Normalisation | clip at the 5th and 99th percentile of the slice's own body pixels (Otsu body mask), scale to 0-255; no HU window | p5-p99 |
| Standard smoothing | Gaussian | sigma 1 |
| Edge-preserving smoothing | Perona-Malik anisotropic diffusion | 30 iterations, kappa 10, gamma 0.2, option 2 |
| Extra | self-guided filter (He et al., 2013) | radius 4, eps 400 |
| Contrast | HE vs CLAHE, applied after diffusion | CLAHE clip 2.0, 4 × 4 tiles |
| Frequency domain | 2D DFT spectrum; homomorphic filter, plain and body-aware | plain: D0 30, γL 0.6, γH 1.4; body-aware: D0 60, γL 0.9, γH 1.2 |

The diffusion output (before CLAHE) is the Phase 2 input. The training sweep (`sweep_train.csv`, one slice per training patient) supports these settings; the comments above `PARAMS` in `run_phase1.py` give the numbers. In short:
- diffusion, 30 iterations and kappa 10: -32% noise inside the tumour for -26% of the boundary gradient; kappa 20-30 removes only 2-3 points more noise but loses 52-62% of the edge;
- Gaussian sigma 1: -21% noise for -25% edge, so more edge is lost per unit of noise removed;
- p99 as the upper clip saturates 0.04% of tumour pixels on average, p95 7.6% (up to 37% on one slice);
- CLAHE with 4 × 4 tiles gives the highest interior CNR at every clip limit.

The settings were fixed before the main run and were not retuned on its slices, because a change would alter the Phase 2 input after the Phase 2 results were known. By interior CNR the chosen diffusion setting ranks 3rd of 16 in the sweep and CLAHE 2nd of 12; the higher-ranked settings remove a little more noise and lose more edge.

## Measures (all on the tumour; ground truth used for measurement only)

- CNR (brief): |mean tumour − mean ring| / std ring, ring = tissue 3-15 px outside the tumour.
- CNR (interior noise): the same difference divided by the noise inside the tumour eroded by 3 px.
- Noise: grey-level std inside the eroded tumour. Edge: mean Sobel gradient on the true tumour boundary.
- PSNR, denoising test: add Gaussian noise (σ = 10), filter, compare with the normalised slice.

## Results on the 18 test slices (means)

| Method | CNR | CNR (interior noise) | Noise inside tumour | Edge on tumour boundary | PSNR, denoising test |
|---|---|---|---|---|---|
| Normalised slice | 1.19 | 3.32 | 18.6 | 201 | – |
| Gaussian, sigma 1 | 1.30 | 5.25 | 12.9 | 146 | 27.5 |
| Anisotropic diffusion | 1.33 | 7.06 | 10.4 | 153 | 27.9 |
| Guided filter | 1.29 | 5.45 | 12.4 | 164 | 30.6 |
| HE (after diffusion) | 1.38 | 13.24 | 13.0 | 143 | – |
| CLAHE (after diffusion) | 1.37 | 5.33 | 17.7 | 183 | – |
| Homomorphic, plain | 0.63 | 1.63 | 5.3 | 66 | – |
| Homomorphic, body-aware | 1.08 | 2.80 | 20.0 | 222 | – |

(Noisy input in the denoising test: PSNR 29.5.)

## Conclusions

1. **Anisotropic diffusion vs Gaussian.** Diffusion leaves less noise inside the tumour on all 18 test slices (10.4 vs 12.9) and on 79 of 81 training slices, and gives the higher CNR. Its edge advantage is small: the mean boundary gradient is higher (153 vs 146), but on only 10 of 18 test slices (37 of 81 training). Many tumour boundaries are low-contrast to begin with (tumour against kidney), which leaves diffusion little edge to protect.
2. **CLAHE vs HE.** The two are level on CNR (1.37 vs 1.38 on test; HE higher on 13 of 18 slices; CLAHE higher on training, 1.71 vs 1.55, but on only 45 of 81 slices). HE's large interior CNR (13.2) comes from flattening the inside of the tumour, not from better separation from its surroundings. Neither method makes the tumour clearly more distinct here. CLAHE keeps more of the boundary (183 vs 143) and does not saturate the image, so it is used for display; Phase 2 segments the diffusion output, not either of these.
3. **Homomorphic filter.** The plain filter lowers CNR on every slice: the air around the body dominates the low frequencies, and suppressing them squashes the tissue grey levels. The body-aware version (air filled with the body mean, output rescaled inside the body) removes that artefact and gives the sharpest edges (222), but it stays below the normalised slice on CNR on 17 of 18 test slices. Damping low frequencies removes tumour-to-background contrast, and boosting high ones boosts noise as much as edges.

## Limitations

- The ring around the tumour mixes healthy kidney, fat and other organs, so the brief's CNR mostly reflects anatomy and moves little between filters; the interior-noise CNR is reported for that reason.
- Small tumours leave small interiors after the 3 px erosion, so the noise measure on them rests on few pixels.
- The main run's slices were chosen because segmentation worked on them, so they lean towards larger, clearer tumours (median tumour area 5,471 mm² in training, 4,428 mm² in test).
- PSNR in the denoising test is measured against the normalised slice, which still holds real CT noise, so removing that noise also lowers PSNR.
