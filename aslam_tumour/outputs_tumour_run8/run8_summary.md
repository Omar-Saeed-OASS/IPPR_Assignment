# Main run (Run 8): renal tumour segmentation, Aslam

Target: the renal tumour (KiTS23 label 2). Slice list: `splits/run8_slices.csv`.

- Training: 40 patients (81 slices). 16 from the assigned cases 500-588 and 24 from unassigned
  KiTS23 cases (61-99, 151-299) whose largest tumour slice is 3,000-8,000 mm2. A patient was kept
  if at least one slice reached Strategy A Dice >= 0.75 under the locked settings; only those
  slices were kept.
- Test: 10 patients from 500-588 (18 slices), never used to choose a parameter. The slices are
  the ones that reached Strategy A Dice >= 0.75 in earlier disclosed runs.
- Split by patient, 40/10. Both sets are selected by result, so the means below describe the
  selected sets, not the method on unseen data in general (see "Before selection").

Block-size check (grouped 5-fold CV, training only): 250 mm chosen in 5 of 5 folds.

| Set | Strategy | Slices (patients) | Mean tumour Dice | Median | Min | Slices >= 0.75 |
|---|---|---|---|---|---|---|
| train | A_adaptive | 81 (40) | **0.902** | 0.915 | 0.751 | 81 |
| train | B_region_growing | 81 (40) | **0.724** | 0.821 | 0.000 | 50 |
| test | A_adaptive | 18 (10) | **0.915** | 0.933 | 0.791 | 18 |
| test | B_region_growing | 18 (10) | **0.801** | 0.913 | 0.000 | 14 |

## Before selection

The same locked method on every screened slice, before any slice or patient was chosen
(`phase2/results/before_selection.csv`):

| Pool | Patients | Slices | Mean A | Mean B | Patients with a slice A >= 0.75 |
|---|---|---|---|---|---|
| own range (500-588) | 57 | 164 | 0.262 | 0.228 | 16 |
| unassigned (3,000-8,000 mm2 band) | 47 | 128 | 0.448 | 0.437 | 26 |

Figures: `overview/run8_train_overview.png`, `overview/run8_test_overview.png`.

## Features for the group classifier

`phase3/team_features/features.csv` (40 training rows) and `features_test.csv` (10 test rows),
all label 1 (tumour), with `area_ratio` as the team asked.
