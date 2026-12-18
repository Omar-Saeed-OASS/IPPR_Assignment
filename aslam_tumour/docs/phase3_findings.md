# Phase 3 findings (Aslam, tumour target): feature extraction

Scope: Phase 3 (i), feature extraction. The classifier (Phase 3 ii) is group work, built by the
group from every member's features file, so no classifier results are reported here.

## What is extracted

One row per patient, from the slice with the largest tumour in the run, in the 12-column format the
group agreed (`scripts/export_team_features.py`, library code in `ippr/features.py`):

| Group | Columns | How |
|---|---|---|
| First-order | intensity_mean, intensity_variance, intensity_skewness | grey levels inside the region on the normalised 0-255 slice (body-percentile clipping, no HU) |
| Shape | area_ratio, circularity, solidity | area_ratio = region pixels / slice pixels (the group's choice); circularity = 4πA / P²; solidity = area / convex-hull area |
| Texture (GLCM) | glcm_contrast, glcm_homogeneity, glcm_energy, glcm_correlation | masked GLCM: 32 grey levels from the region's own min-max, neighbour distance 1 mm (converted to pixels per scan), symmetric, averaged over 0°, 45°, 90°, 135° |

The region is the **predicted** Strategy A tumour mask (largest connected piece), so the features
come from the segmented ROI, as the brief asks. The ground truth only sets the label: 1 = tumour
if at least half the region is tumour, 0 = healthy kidney if at least half is healthy kidney,
2 = unknown otherwise.

The masked GLCM quantises only the region's pixels to levels 1-32, sets everything outside to 0,
and then drops row and column 0, so pixel pairs that cross the region's outline are not counted.

## Main run files

`outputs_tumour_run8/phase3/team_features/`: `features.csv` (40 training patients) and
`features_test.csv` (10 test patients), re-exported on 18 Dec 2026 from the final main run (no
automatic search window; Strategy B now k-means; below-target slices added; test slices re-picked).
The features come from Strategy A's regions, which the change of Strategy B does not affect. All 50
rows are label 1 (tumour): the below-target slices were chosen so that each patient's row stays a
tumour row. No row is empty. Earlier versions are in `history/run8_with_window_18dec/` and
`history/run8_noroi_regiongrowing_18dec/` (local).

Feature means (`feature_summary.csv`):

| Feature | Training mean (std), n = 40 | Test mean (std), n = 10 |
|---|---|---|
| intensity_mean | 112.8 (18.3) | 125.0 (19.5) |
| intensity_variance | 394 (258) | 463 (299) |
| intensity_skewness | -0.19 (0.57) | -0.33 (0.22) |
| area_ratio | 0.034 (0.020) | 0.022 (0.016) |
| circularity | 0.73 (0.09) | 0.70 (0.16) |
| solidity | 0.93 (0.03) | 0.91 (0.06) |
| glcm_contrast | 9.0 (6.0) | 12.5 (8.6) |
| glcm_homogeneity | 0.38 (0.08) | 0.32 (0.07) |
| glcm_energy | 0.103 (0.026) | 0.097 (0.024) |
| glcm_correlation | 0.71 (0.15) | 0.57 (0.16) |

## Observations for the group

- The test regions are brighter (mean 125 vs 113), smaller in the frame (area_ratio 0.022 vs 0.034)
  and coarser in texture (higher contrast, lower homogeneity and correlation) than the training
  tumours. The test patients all come from 500-588, while 24 of the 40 training patients come from
  other KiTS23 cases with mid-sized tumours, so the two sets are not drawn from the same population.
- Every row is a tumour, so Aslam's file gives the group classifier no false-alarm examples; those
  have to come from the other members' files.
- area_ratio depends on the field of view, so it is not a physical size; the same tumour gives a
  different value on a scan with a wider reconstruction.
- The GLCM settings (32 levels, 1 mm) must match the other members' files before they are merged.
