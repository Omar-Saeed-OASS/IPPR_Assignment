# Phase 2 findings (target organ: renal tumour)

Main run: `phase2_output/train/`. Code:
- `phase2/common.py`: data loading, ROI, split, metrics.
- `phase2/s1_morphology.py`: custom structuring elements and mask refinement.
- `phase2/s2_segmentation.py`: both strategies.
- `phase2/s3_validation.py`: scoring, parameter choice, figures.
- The same pipeline is in `phase2.ipynb`.

## 1. Data and split

- **Training cases.** 40 patients, KiTS23 cases 400-439, one slice each (the slice with the largest tumour area). The cases are consecutive: none was added or removed because of its segmentation result.
- **Tune / held-out split.** Random by patient (seed 42) into 28 tuning patients and 12 held-out patients.
  - Held-out cases: 400, 401, 402, 408, 412, 413, 414, 415, 417, 433, 434, 438.
  - Parameters were chosen on the tuning patients only.
- **Tumour sizes.** The true tumour area on the chosen slices is 111-20,357 mm² (median 1,079 mm²; median long axis 42.9 mm). 4 slices have more than one separate tumour piece.
- **Phase 3 test split.** Cases 440-449 (10 patients) were run once through the frozen pipeline (Phase 1 bilateral filter, watershed T = 65). They were not used to choose anything.

## 2. Method

**Input.** The Phase 1 output (bilateral filter). No HU values are used. Every grey-level threshold comes from the slice itself.

**Region of interest (semi-automatic protocol).**
- Both strategies work inside a rectangular ROI around the tumour, as a user would draw it.
- In this study the ROI is simulated from the ground truth:
  - It is the bounding box of the dominant tumour piece, enlarged by 25% of its height and width per side, plus 3 px.
  - The seed is the ROI centre. The seed disc radius is max(2, shorter ROI side / 8).
- The ground truth is used only for this box and for scoring; no segmentation step reads the mask itself.
- The ROI is not drawn on the figures.
- Section 5 tests how sensitive the result is to the box.

**Shared steps.**
1. A 7 × 7 median filter evens out the heterogeneous tumour texture (necrotic and enhancing parts) before thresholding.
2. Every raw mask is refined with the same morphology (`refine_mask`, custom disc structuring elements):
   1. Opening with a disc of radius 2, to cut thin bridges to neighbouring tissue.
   2. Keep the connected component at the seed.
   3. Closing with a disc of radius 3.
   4. Fill holes.
   5. Take the convex hull.

**Strategy A, Multi-Otsu thresholding.**
- K − 1 thresholds are chosen inside the ROI to maximise the between-class variance.
- The tumour is the class that covers most of the seed disc. K is the tuned parameter.

**Strategy B, marker-controlled watershed.**
- Relief: morphological gradient (disc radius 1) of the 5 × 5 Gaussian-smoothed slice.
- Tumour marker: the seed disc.
- Background marker: everything outside the ROI, plus ROI pixels whose median-filtered grey level differs from the seed's median by more than T. T is the tuned parameter.
- The relief is flooded from the markers. The two floods meet on the strongest gradient ridge between tumour and surroundings.

## 3. Parameters

- **Tuned.** K (2, 3, 4) and T (25, 35, 50, 65) were swept, and the value with the highest mean Dice on the 28 tuning patients was kept: K = 4 and T = 65.
- **Fixed by hand.** The other settings were set during development and not swept: median 7 × 7, opening radius 2, closing radius 3, ROI padding 25%, Gaussian 5 × 5, gradient disc radius 1.
- **Held-out cases.** Nothing was tuned on the 12 held-out patients or on cases 440-449.

## 4. Results

| Set | Strategy | Patients | Dice mean ± std | IoU | Precision | Recall | Slices >= 0.75 |
|---|---|---|---|---|---|---|---|
| held-out | A, Multi-Otsu (K = 4) | 12 | 0.677 ± 0.201 | 0.545 | 0.805 | 0.723 | 4 |
| held-out | **B, watershed (T = 65)** | 12 | **0.835 ± 0.085** | 0.726 | 0.748 | 0.969 | 9 |
| tuning | A, Multi-Otsu (K = 4) | 28 | 0.741 | 0.609 | 0.727 | 0.820 | 16 |
| tuning | B, watershed (T = 65) | 28 | 0.869 | 0.775 | 0.847 | 0.914 | 27 |
| Phase 3 test, 440-449 | B, watershed (T = 65) | 10 | **0.876** | – | – | – | 9 |

**Selected strategy:** B, marker-controlled watershed. It meets the Dice ≥ 0.75 target on the held-out patients and on the Phase 3 test split. Strategy A does not meet it (see Section 6).

**Phase 3 test Dice per case:** 440 0.957, 441 0.864, 442 0.903, 443 0.937, 444 0.747, 445 0.806, 446 0.945, 447 0.782, 448 0.900, 449 0.922.

**Parameter study, mean Dice:**

| Strategy | Setting | Tuning | Held-out |
|---|---|---|---|
| A | K = 2 | 0.594 | 0.573 |
| A | K = 3 | 0.680 | 0.734 |
| A | **K = 4** | **0.741** | 0.677 |
| B | T = 25 | 0.793 | 0.746 |
| B | T = 35 | 0.862 | 0.803 |
| B | T = 50 | 0.868 | 0.852 |
| B | **T = 65** | **0.869** | 0.835 |

T = 50 and T = 65 are almost tied on the tuning patients. T = 50 does slightly better on the held-out patients (0.852), but the choice was made on the tuning patients and kept. K = 3 scores higher than K = 4 on the held-out patients, which shows how unstable Multi-Otsu is from patient to patient.

## 5. Robustness to the ROI

Tested on the held-out patients: the ROI centre was shifted by up to ± 15% of the box size and the box was scaled by 0.9-1.3, with 5 random trials per patient.

| Strategy | Dice, simulated ROI | Dice, perturbed ROI | Change |
|---|---|---|---|
| A, Multi-Otsu | 0.677 | 0.733 ± 0.151 | +0.057 |
| B, watershed | 0.835 | 0.819 ± 0.108 | -0.017 |

- **Watershed.** Dice drops by only 0.017, so it does not depend on a box drawn exactly around the tumour.
- **Multi-Otsu.** It changes more and in both directions, because its thresholds depend on which grey levels the box happens to contain.

## 6. Failure cases

**Watershed, held-out patients below 0.75** (`phase2_output/train/s3_validation/failures.png`):

| Case | Dice | Precision | Recall | Cause |
|---|---|---|---|---|
| 400 | 0.690 | 0.527 | 0.998 | leak into adjacent kidney / tissue of the same grey level |
| 417 | 0.704 | 0.544 | 0.999 | same |
| 401 | 0.731 | 0.589 | 0.964 | same |

- **The watershed fails by adding tissue, not by missing tumour.** Recall is 0.969 on the held-out patients but precision only 0.748. The worst tuning patient (424, Dice 0.702, precision 0.54) fails the same way.
- **Where the leak happens.** Where the tumour touches the kidney without a clear grey-level step, there is no gradient ridge to stop the flood.
- **The convex hull adds to the leak.** It closes any dent the leak leaves, so the extra region grows further.

**Multi-Otsu, worst held-out patients:**

| Case | Dice | Precision | Recall | Failure mode |
|---|---|---|---|---|
| 433 | 0.214 | 1.000 | 0.120 | under-segmentation |
| 400 | 0.475 | 0.311 | 1.000 | leak |
| 401 | 0.560 | 1.000 | 0.389 | under-segmentation |
| 415 | 0.570 | 0.998 | 0.398 | under-segmentation |
| 434 | 0.642 | 0.990 | 0.475 | under-segmentation |

Multi-Otsu fails both ways:
- **Under-segmentation (most cases).** Necrotic or cystic parts of the tumour fall into a different grey-level class from the part under the seed.
- **Leakage (case 400).** Enhancing kidney cortex falls into the same class as the tumour.

**Why Strategy A misses the target (held-out Dice 0.677).** Multi-Otsu uses only the grey-level histogram of the ROI and has no spatial or edge information. A heterogeneous tumour therefore splits across classes, and neighbouring tissue of the same brightness joins it. The watershed places the boundary on the strongest edge between the two markers instead, which is why it reaches the target.

## 7. Limitations

- **The ROI comes from the ground truth.**
  - The results describe semi-automatic use, with a user who marks a box around the tumour. They are not fully automatic detection.
  - The perturbation test shows that a less exact box costs the watershed little. It does not cover a box placed on the wrong structure.
- **Small held-out set.** 12 patients, so one bad case moves the mean by several points.
- **Favourable slices.** Each slice is the patient's largest tumour cross-section, which favours large, visible tumours.
- **Limited scoring.** Only the dominant tumour piece is scored. On the 4 slices with several pieces, the others are not segmented.
- **2D only.** Neighbouring slices could help separate tumour from kidney.
- **Untuned settings.** Six morphology and pre-filter settings were fixed by hand on the training patients, not cross-validated.
