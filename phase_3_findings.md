# Phase 3 findings (target organ: healthy kidney): feature extraction

Scope: Phase 3 (i), feature extraction. The classifier (Phase 3 ii) is built by the group from every member's features file, so no classifier results are reported here.

Code: `extract_roi_features()` and `run_kidney_pipeline()` in `kidney_omar_all_phases.py` (with unknown/non-kidney slices extracted via `unknown_slices.py`).

## What is extracted

There is one row per case (keeping the largest valid segmented ROI for 1-row-per-case parity, with `MIN_ROI_AREA = 50` px), in the 12-column schema (`case_id`, `label`, plus 10 features) the group agreed.

| Group | Columns | How |
|---|---|---|
| First-order | `intensity_mean`, `intensity_variance`, `intensity_skewness` | Population statistics (`ddof=0`, biased skewness) computed on the **raw** `uint8` CT slice inside the ROI (`0–255`, no HU window) |
| Shape | `area_ratio`, `circularity`, `solidity` | `area_ratio = region_area / image_area` (`512 × 512` slice); `circularity = 4πA / P²`; `solidity = prop.solidity` |
| Texture (GLCM) | `glcm_contrast`, `glcm_homogeneity`, `glcm_energy`, `glcm_correlation` | Masked GLCM: ROI quantised to 32 levels (`bins 1..32`, bin `0` reserved for background), distance `1` pixel, symmetric, averaged over `0°`, `45°`, `90°`, `135°` |

**Region.** Features are extracted from the **predicted** Phase 2 mask (`phase_2_process`: body-masked Marker-Controlled Watershed after morphological closing, contour filling, and rim dilation). No ground truth is read during feature extraction.

**Label.** Healthy kidney rows carry `label = 0` (supplemented in the combined training/test tables by `label = 1` tumour rows from teammates and `label = 2` unknown/non-kidney slices).

**Masked GLCM.** Background pixels inside the bounding box are assigned bin `0`, and row/column `0` of `graycomatrix` are dropped before normalizing each angle slice (`glcm_foreground / angle_totals`). Cross-boundary background pairs are therefore excluded from texture statistics.

## Files

In the group feature splits (`training_v3.csv` / `testing_v1.csv` and earlier `v1`/`v2` iterations):
- Healthy kidney training cases: 42 patients (`case_00000`–`case_00041` / 70/30 split across the 60 kidney slices, with duplicate per-case rows resolved to 1 ROI per case and `0` NaNs).
- Held-out healthy kidney test cases: 18 patients (evaluated unchanged through Phases 1–3).
- Unknown / non-kidney slices (`label = 2`): extracted separately using the same 10-feature schema.

*(Exact per-split healthy-only mean/std tables for this file were not attached in this turn; plug in the `label == 0` rows from your latest `training_v3.csv` / `testing_v1.csv` export when pasting final tables.)*

## Observations for the group

- **Raw-slice intensity vs. enhanced-slice segmentation.** Phase 2 runs on the enhanced image (`phase_1_process`), while Phase 3 measures first-order and GLCM features on the **raw `uint8` slice** so enhancement contrast stretching does not distort downstream feature parity.
- **One-ROI-per-case rule prevents duplicates.** Bilateral kidneys can both pass Phase 2; keeping the largest component (`prop.area >= 50`) avoids duplicate `case_id` rows and `area_ratio` NaNs during 5-fold cross-validation.
- **Zero-ROI / non-kidney handling.** When Phase 2 returns an empty mask (e.g., blank or non-kidney slices), `extract_roi_features` returns `None` rather than fabricating zeroed radiomics.
- **Cross-member schema & pipeline drift.** Merging features across members requires enforcing the exact `FEATURE_COLUMNS` names and units—especially `area_ratio` (not raw `area` in $\text{mm}^2$/pixels) and consistent GLCM quantization—so classifiers do not split on extraction artifacts.