# Phase 3 findings (tumour target): feature extraction

Scope: Phase 3 (i), feature extraction. The classifier (Phase 3 ii) is built by the group from every member's features file, so no classifier results are reported here.

Code: `phase3.ipynb`, Section 1, and the test-split cells at the top of the notebook.

## What is extracted

There is one row per patient, from the slice with the largest tumour, in the 12-column format the group agreed.

| Group | Columns | How |
|---|---|---|
| First-order | intensity_mean, intensity_variance, intensity_skewness | grey levels inside the region on the Phase 1 output (P2-P98 body-percentile normalisation, then bilateral filter; no HU) |
| Shape | area_ratio, circularity, solidity | area_ratio = region pixels / slice pixels (the group's choice); circularity = 4πA / P²; solidity = contour area / convex-hull area |
| Texture (GLCM) | glcm_contrast, glcm_homogeneity, glcm_energy, glcm_correlation | masked GLCM: the 0-255 grey levels quantised to 32 levels, neighbour distance 1 pixel, symmetric, averaged over 0°, 45°, 90°, 135° |

**Region.** The region is the **predicted** Phase 2 mask (watershed, T = 65, after morphological refinement), so the features come from the segmented ROI, as the brief asks. The ground truth is not read in this step.

**Label.** Every row has label 1 (tumour), because each mask is the segmentation of the tumour the ROI encloses.

**Masked GLCM.** Pixels outside the mask are set to level 0, and row and column 0 of the matrix are then dropped. Pixel pairs that cross the region's outline are therefore not counted.

## Files

In `phase3_output/`:
- `tumor_features.csv`: 40 training patients, 400-439.
- `tumor_features_test.csv`: 10 test patients, 440-449.

The test patients went through Phase 1 and Phase 2 with the settings frozen on the training patients. Their mean segmentation Dice is 0.876, with 9 of 10 at 0.75 or above; the lowest is case 444 at 0.747.

Feature means:

| Feature | Training mean (std), n = 40 | Test mean (std), n = 10 |
|---|---|---|
| intensity_mean | 160.4 (31.3) | 146.1 (25.1) |
| intensity_variance | 703 (368) | 505 (272) |
| intensity_skewness | -0.36 (1.45) | -0.42 (1.14) |
| area_ratio | 0.018 (0.029) | 0.005 (0.005) |
| circularity | 0.87 (0.04) | 0.88 (0.04) |
| solidity | 0.984 (0.006) | 0.981 (0.006) |
| glcm_contrast | 2.73 (2.34) | 2.70 (2.10) |
| glcm_homogeneity | 0.70 (0.13) | 0.70 (0.14) |
| glcm_energy | 0.27 (0.13) | 0.30 (0.13) |
| glcm_correlation | 0.85 (0.10) | 0.81 (0.10) |

## Observations for the group

- **The test tumours are smaller and slightly darker.** They take up much less of the frame (area_ratio 0.005 vs 0.018), are a little darker (146 vs 160) and are less varied inside (variance 505 vs 703). The texture features are close between the two sets.
- **Solidity and circularity carry little information.** Phase 2 ends with a convex hull, so solidity is almost constant (0.98 ± 0.006) and circularity is high on every patient. These two columns will separate classes poorly in my rows.
- **No negative examples.** Every row is a tumour, so my file gives the group classifier no false-alarm (label 0) examples.
- **area_ratio is not a physical size.** It depends on the field of view: the same tumour gives a different value on a scan with a wider reconstruction.
- **Check the settings against the other members' files before merging.**
  - Aslam's file uses 32 levels taken from the region's own min-max and a 1 mm neighbour distance. Mine uses 32 levels over the fixed 0-255 range and a 1-pixel distance.
  - Our normalisations also differ (P2-P98 here, P5-P99 in his).
  - The scales therefore do not match: his mean glcm_contrast is about 9-13 and mine about 2.7.
  - If the files are merged unchanged, the classifier may learn whose pipeline produced a row rather than what the tissue is. The settings should be aligned, or each member's features standardised, before training.
