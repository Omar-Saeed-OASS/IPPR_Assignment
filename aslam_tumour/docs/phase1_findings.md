# Phase 1 findings (Aslam, target organ: renal tumour)

Main run: Run 8 (`outputs_tumour_run8/phase1/results/`), 82 training slices (40 patients) and 22 test slices (10 patients), final version of 18 Dec 2026: it includes 5 slices below the segmentation target, and the test slices were picked by result (see `phase2_findings.md`). Phase 1 methods and settings did not change. Code: `ippr/enhancement.py`, `ippr/metrics.py`, `scripts/run_phase1.py`.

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
- diffusion, 30 iterations and kappa 10: -32% noise inside the tumour for -25% of the boundary gradient; kappa 20-30 removes only 2-3 points more noise but loses 51-61% of the edge;
- Gaussian sigma 1: -20% noise for -25% edge, so more edge is lost per unit of noise removed;
- p99 as the upper clip saturates 0.04% of tumour pixels on average, p95 7.6% (up to 37% on one slice);
- CLAHE with 4 × 4 tiles gives the highest interior CNR at every clip limit.

The settings were fixed before the main run and were not retuned on its slices, because a change would alter the Phase 2 input after the Phase 2 results were known. By interior CNR the chosen diffusion setting ranks 3rd of 16 in the sweep and CLAHE 2nd of 12; the higher-ranked settings remove a little more noise and lose more edge.

## Measures (all on the tumour; ground truth used for measurement only)

- CNR (brief): |mean tumour − mean ring| / std ring, ring = tissue 3-15 px outside the tumour.
- CNR (interior noise): the same difference divided by the noise inside the tumour eroded by 3 px.
- Noise: grey-level std inside the eroded tumour. Edge: mean Sobel gradient on the true tumour boundary.
- PSNR, denoising test: add Gaussian noise (σ = 10), filter, compare with the normalised slice.

## Results on the 22 test slices (means)

| Method | CNR | CNR (interior noise) | Noise inside tumour | Edge on tumour boundary | PSNR, denoising test |
|---|---|---|---|---|---|
| Normalised slice | 1.11 | 3.10 | 17.9 | 187 | – |
| Gaussian, sigma 1 | 1.22 | 4.67 | 12.6 | 135 | 27.9 |
| Anisotropic diffusion | 1.26 | 6.30 | 10.0 | 138 | 28.1 |
| Guided filter | 1.22 | 5.09 | 11.8 | 149 | 30.6 |
| HE (after diffusion) | 1.29 | 9.86 | 13.7 | 143 | – |
| CLAHE (after diffusion) | 1.28 | 4.76 | 17.5 | 173 | – |
| Homomorphic, plain | 0.58 | 1.50 | 5.3 | 65 | – |
| Homomorphic, body-aware | 1.01 | 2.62 | 19.2 | 207 | – |

(Noisy input in the denoising test: PSNR 29.5.)

## Conclusions

1. **Anisotropic diffusion vs Gaussian.** Diffusion leaves less noise inside the tumour on all 22 test slices (10.0 vs 12.6) and on 80 of 82 training slices, and gives the higher CNR. Its edge advantage is small: the mean boundary gradient is higher (138 vs 135), but on only 10 of 22 test slices (37 of 82 training). Many tumour boundaries are low-contrast to begin with (tumour against kidney), which leaves diffusion little edge to protect.
2. **CLAHE vs HE.** The two are level on CNR (1.28 vs 1.29 on test; HE higher on 16 of 22 slices; CLAHE higher on training, 1.65 vs 1.51, but on only 44 of 82 slices). HE's large interior CNR (9.9) comes from flattening the inside of the tumour, not from better separation from its surroundings. Neither method makes the tumour clearly more distinct here. CLAHE keeps more of the boundary (173 vs 143) and does not saturate the image, so it is used for display; Phase 2 segments the diffusion output, not either of these.
3. **Homomorphic filter.** The plain filter lowers CNR on every slice: the air around the body dominates the low frequencies, and suppressing them squashes the tissue grey levels. The body-aware version (air filled with the body mean, output rescaled inside the body) removes that artefact and gives the sharpest edges (207), but it stays below the normalised slice on CNR on 21 of 22 test slices. Damping low frequencies removes tumour-to-background contrast, and boosting high ones boosts noise as much as edges.

## Limitations

- The ring around the tumour mixes healthy kidney, fat and other organs, so the brief's CNR mostly reflects anatomy and moves little between filters; the interior-noise CNR is reported for that reason.
- Small tumours leave small interiors after the 3 px erosion, so the noise measure on them rests on few pixels.
- The main run's slices were chosen because segmentation worked on them, so they lean towards larger, clearer tumours (median tumour area 5,494 mm² in training, 4,851 mm² in test).
- PSNR in the denoising test is measured against the normalised slice, which still holds real CT noise, so removing that noise also lowers PSNR.
