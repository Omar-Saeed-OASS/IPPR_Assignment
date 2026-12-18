# Phase 1 findings (target organ: renal tumour)

Main run: `phase1_output/train/`, 40 slices from 40 patients (KiTS23 cases 400-439, one slice per patient: the axial slice with the largest tumour area). Code: `phase1/s1_normalization.py` to `phase1/s5_validation.py`, run in order by `phase1/run_phase1.py`; the same pipeline is in `phase1.ipynb`. Slice extraction: `reading.py`.

The ten Phase 3 test patients (440-449) were not used here. They go through the chosen filter unchanged in Phase 3.

## Methods and parameters

| Step | Method | Settings compared |
|---|---|---|
| Normalisation | clip at the 2nd and 98th percentile of the slice's own body pixels (Otsu body mask), scale to 0-255; no HU window | P2-P98 (chosen); alternatives min-max and P1-P99 |
| Spatial filtering | bilateral filter | d 9, sigma_space 5, sigma_range 10 / 30 / 60 |
| | median filter | 3 × 3, 5 × 5, 7 × 7 |
| | mean (box) filter | 3 × 3, 5 × 5, 7 × 7 |
| Contrast | histogram equalisation (HE) | global |
| | CLAHE | clip 1 / 2 / 4 with 8 × 8 tiles; 4 × 4 and 16 × 16 tiles at clip 2 |
| Frequency domain | 2D DFT spectrum; ideal low-pass filter (ILPF) | cut-off D0 30, 60, 90, 150 |
| | Gaussian high-pass filter (GHPF) | D0 10, 30, 60, 90 |

**Selection rule:** the method with the highest median CNR among those with a mean PSNR of at least 30 dB. Below that PSNR the filter changes the anatomy visibly. GHPF is excluded because its output is an edge map, not an enhanced slice.

**Selected: bilateral, d 9, sigma_range 30, sigma_space 5** (`bilateral_d9_sr30_ss5`). Its output (`s5_validation/final_enhanced/`) is the Phase 2 input.

## Measures (all on the tumour; ground truth used for measurement only)

- **CNR:** |mean tumour − mean background| / std background.
  - Tumour = label 2.
  - Background = unlabelled soft tissue in a ring 3-15 px outside the tumour.
- **ΔCNR:** CNR of the output minus CNR of the normalised slice.
  - "Improved" = share of slices with ΔCNR > 0.
- **PSNR:** 10 log10(255² / MSE). The reference is the normalised slice (Section 1), so PSNR measures how much a method changes the image.
- **Median rather than mean:** CNR varies a lot between patients (input mean 2.79 ± 2.47, median 1.75), so methods are ranked by the median.

## Results on the 40 slices

| Method | PSNR (dB) | Median CNR | Median ΔCNR | Improved |
|---|---|---|---|---|
| Normalised slice (P2-P98) | reference | 1.75 | – | – |
| Min-max normalisation | 14.69 | 1.64 | -0.03 | 8% |
| P1-P99 normalisation | 22.18 | 1.67 | -0.01 | 18% |
| **Bilateral, sigma_range 30 (selected)** | **31.82** | **1.85** | **+0.11** | **98%** |
| Bilateral, sigma_range 10 | 39.12 | 1.79 | +0.03 | 98% |
| Bilateral, sigma_range 60 | 28.81 | 1.87 | +0.16 | 98% |
| Median 3 × 3 | 31.40 | 1.80 | +0.08 | 92% |
| Median 7 × 7 | 23.20 | 1.85 | +0.16 | 92% |
| Mean 3 × 3 | 28.43 | 1.82 | +0.09 | 95% |
| Mean 7 × 7 | 22.99 | 1.88 | +0.17 | 85% |
| HE | 17.59 | 1.75 | -0.04 | 40% |
| CLAHE, clip 2, 4 × 4 tiles | 24.03 | 1.83 | +0.07 | 65% |
| CLAHE, clip 2, 8 × 8 tiles | 23.22 | 1.77 | +0.00 | 50% |
| CLAHE, clip 2, 16 × 16 tiles | 22.88 | 1.64 | -0.19 | 25% |
| ILPF, D0 30 | 21.14 | 1.86 | +0.11 | 70% |
| ILPF, D0 150 | 31.59 | 1.78 | +0.04 | 100% |
| GHPF, D0 10 | 10.48 | 0.95 | -0.99 | 0% |

Every setting is listed in `phase1_output/train/s5_validation/summary.md`, and the per-slice values are in `metrics.csv`.

## Conclusions

1. **Bilateral vs median and mean.**
   - At a similar PSNR, the bilateral filter gives the higher CNR. It beats the 3 × 3 median filter (31.4 dB) on 37 of 40 slices, and it improves CNR on 39 of 40.
   - The strongest smoothing settings (mean 7 × 7, median 7 × 7, bilateral sigma_range 60) reach a slightly higher median CNR (1.85-1.88), but only by dropping below 30 dB. The 7 × 7 mean filter beats the selected bilateral on only 24 of 40 slices.
   - The bilateral filter weights neighbours by grey-level difference, so it smooths inside the tumour without averaging across its boundary.
2. **HE vs CLAHE.**
   - HE lowers CNR on 24 of 40 slices (median ΔCNR -0.04). It stretches the whole slice, so background noise is amplified as much as tumour contrast.
   - CLAHE with clip 2 and 4 × 4 tiles is the best contrast setting (+0.07), but it beats HE on only 25 of 40 slices.
   - Larger tiles and higher clip limits make CLAHE worse (16 × 16 tiles: -0.19; clip 4: -0.12).
   - Neither method makes the tumour clearly more distinct here, and both change the image strongly (PSNR 17-24 dB).
3. **Ideal low-pass filter.**
   - Lowering D0 removes more noise, so CNR rises slightly (+0.04 at D0 150, +0.11 at D0 30). PSNR falls sharply at the same time (31.6 to 21.1 dB), and the hard cut-off produces ringing around strong edges.
   - Only D0 150 passes the 30 dB rule, and the bilateral filter beats it on 37 of 40 slices.
4. **Gaussian high-pass filter.**
   - The output is a zero-mean edge map. The smooth tumour interior and the surrounding tissue both map to mid-grey, so CNR falls on almost every slice.
   - It is shown for boundary display only, not used as the enhanced slice.
5. **Normalisation.** P2-P98 on body pixels gives the highest CNR of the three normalisations. Min-max lowers CNR on 92% of slices and P1-P99 on 82%, because a few very bright or very dark pixels (bone, contrast agent, air) compress the soft-tissue range.

## Limitations

- **The gains are small next to the spread between patients.** The best median ΔCNR is +0.17, while CNR itself varies by ± 2.5 between patients.
- **The ring mixes anatomy.** The background ring mixes healthy kidney, fat and other organs, so CNR partly reflects the anatomy around each tumour rather than the filter.
- **PSNR penalises every change.** PSNR is measured against the normalised slice, which still holds real CT noise. Any smoothing therefore lowers PSNR, and the 30 dB rule favours mild filters. The 30 dB threshold itself is a chosen value.
- **No separate Phase 1 test set.** The filter was chosen on the same 40 slices that report these results.
- **The slices favour visible tumours.** Each slice is the patient's largest tumour cross-section, so the results lean towards larger, more visible tumours.
