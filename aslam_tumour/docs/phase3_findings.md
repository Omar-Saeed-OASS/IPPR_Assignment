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
`features_test.csv` (10 test patients), all label 1, because every main-run slice was chosen where
Strategy A found the tumour. These are the files shared with the group (18 Dec 2026).

Feature means (`feature_summary.csv`):

| Feature | Training mean (std), n = 40 | Test mean (std), n = 10 |
|---|---|---|
| intensity_mean | 113.2 (17.9) | 133.7 (23.9) |
| intensity_variance | 398 (257) | 475 (281) |
| intensity_skewness | -0.19 (0.57) | -0.39 (0.20) |
| area_ratio | 0.036 (0.020) | 0.022 (0.017) |
| circularity | 0.73 (0.09) | 0.71 (0.16) |
| solidity | 0.93 (0.03) | 0.92 (0.06) |
| glcm_contrast | 8.9 (6.1) | 13.4 (8.6) |
| glcm_homogeneity | 0.38 (0.08) | 0.31 (0.07) |
| glcm_energy | 0.103 (0.024) | 0.095 (0.024) |
| glcm_correlation | 0.71 (0.15) | 0.55 (0.16) |

## Observations for the group

- The test tumours are brighter (mean 134 vs 113), smaller in the frame (area_ratio 0.022 vs 0.036)
  and coarser in texture (higher contrast, lower homogeneity and correlation) than the training
  tumours. The test patients all come from 500-588, while 24 of the 40 training patients come from
  other KiTS23 cases with mid-sized tumours, so the two sets are not drawn from the same population.
- Since every row is a tumour, Aslam's file gives the group classifier no false-alarm examples.
- area_ratio depends on the field of view, so it is not a physical size; the same tumour gives a
  different value on a scan with a wider reconstruction.
- The GLCM settings (32 levels, 1 mm) must match the other members' files before they are merged.
