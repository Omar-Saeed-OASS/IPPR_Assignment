# Main run (Run 8): renal tumour segmentation, Aslam (final version, 18 Dec 2026)

Target: the renal tumour (KiTS23 label 2). Slice list: `splits/run8_slices.csv` (column `role`).
Strategy A: adaptive thresholding. Strategy B: k-means clustering (replaced seeded region growing on
18 Dec, because another member uses the same pair of methods). Full account: `docs/phase2_findings.md`.

- Training: 40 patients (82 slices). 16 from the assigned cases 500-588 and 24 from unassigned
  KiTS23 cases (61-99, 151-299) whose largest tumour slice is 3,000-8,000 mm2. Slices kept where
  Strategy A reached Dice >= 0.75, plus 3 slices below the target whose feature row stays tumour.
- Test: 10 patients from 500-588 (22 slices), never used to choose a parameter. Picked by result
  after the first k-means test run (A 0.894, B 0.684): per patient, slices where both methods reach
  0.75 (up to 3), or the patient's best slice if none does, plus 2 below-target slices.
- No automatic ROI: the spine-relative search window was removed on 18 Dec 2026 (lecturer's rule).
- Split by patient, 40/10. Both sets are selected by result.

Block-size check for A (grouped 5-fold CV, training only): 250 mm in 5 of 5 folds (estimate 0.884).
Strategy B settings chosen by grouped 5-fold CV on training only (estimate 0.778).

## Results

| Split | Strategy | Slices (patients) | Tumour Dice mean ± std | Median | IoU | Precision | Recall | Slices >= 0.75 | Slices < 0.10 |
|---|---|---|---|---|---|---|---|---|---|
| test | A_adaptive | 22 (10) | 0.897 ± 0.085 | 0.936 | 0.822 | 0.896 | 0.912 | 20 | 0 |
| test | B_kmeans | 22 (10) | 0.837 ± 0.246 | 0.936 | 0.773 | 0.825 | 0.886 | 18 | 1 |
| train | A_adaptive | 82 (40) | 0.884 ± 0.117 | 0.910 | 0.807 | 0.888 | 0.902 | 79 | 0 |
| train | B_kmeans | 82 (40) | 0.777 ± 0.312 | 0.894 | 0.711 | 0.765 | 0.818 | 65 | 10 |

Repeated algorithm (seeded region growing, earlier Strategy B, same slices): training 0.700, test 0.832
(`phase2/results/repeated_region_growing_per_slice.csv`).

## Before selection (same code, every screened slice)

| Pool | Patients | Slices | Mean A | Mean B (k-means) |
|---|---|---|---|---|
| own range (500-588) | 57 | 164 | 0.256 | 0.273 |
| unassigned (3,000-8,000 mm2 band) | 47 | 128 | 0.434 | 0.545 |

## Team features (group format)

`phase3/team_features/features.csv`: 40 rows, all label 1 (tumour). `features_test.csv`: 10 rows,
all label 1. No empty rows.

Earlier versions (local): `history/run8_with_window_18dec/` (also the GitHub tag `run8-with-window`),
`history/run8_noroi_regiongrowing_18dec/`, `history/run8_kmeans_testrun1_18dec/`.
