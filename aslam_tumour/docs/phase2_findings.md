# Phase 2 findings (Aslam, target organ: renal tumour)

Main run: Run 8 (`outputs_tumour_run8/phase2/`), final version of 18 Dec 2026 (evening). Code: `ippr/tumour_segmentation.py` (both strategies and the shared blob selection), `ippr/segmentation.py` (shared morphology, spine, local mean), `scripts/run_phase2_tumour.py` (runs, scores, figures).

Three changes were made on 18 Dec, all disclosed below:
1. The automatic search window was removed, because the lecturer ruled out automatic ROIs (section 3).
2. Strategy B is now k-means clustering instead of seeded region growing (section 3). Another team member had chosen the same pair of methods (adaptive thresholding and seeded region growing) first. The lecturer said no two members may use the same combination, that active contours may not be used, and that k-means is acceptable given the short notice. The lecturer also asked for the repeated algorithms to be reported, so the region-growing results on the same slices are given in section 4.
3. Slices below the target were added, and the test slices were picked again by result after the first k-means test run (section 1).

Earlier versions are kept locally: `history/run8_with_window_18dec/` (the first Run 8, also on GitHub under the tag `run8-with-window`), `history/run8_noroi_regiongrowing_18dec/` (no window, region growing as B) and `history/run8_kmeans_testrun1_18dec/` (k-means, first test run).

## 1. Data and how the slices were chosen

- Slice list: `splits/run8_slices.csv` (the `role` column says why each slice is there). Split by patient, 40 training / 10 test, the split the lecturer recommended. No patient is in both sets.
- Training: 40 patients, 82 slices. 16 from the assigned cases 500-588 and 24 from KiTS23 cases not assigned to any group member (61-99, 151-299), which the lecturer allowed provided they do not overlap with other members' cases.
  1. Candidates were limited by tumour size from the ground-truth labels: the largest or near-largest tumour cross-sections of each patient (up to three) for cases 500-588, and a 3,000-8,000 mm² band for the unassigned cases.
  2. Slices where Strategy A reached a tumour Dice of at least 0.75 were kept (79 slices; the unassigned patients were ranked by the mean of A and the old Strategy B, region growing, when they were first screened).
  3. Three slices below the target were added from the same patients' unused candidate slices: slices where Strategy A's Dice was under 0.75 but its region was still mostly tumour (precision >= 0.5), so that each patient's feature row stays a tumour row. In each set the largest tumours were taken, from different patients: 262_s035, 245_s053, 530_s057.
- Test: 10 patients from 500-588, never used to set a parameter, 22 slices.
  - First k-means test run (the previous test slices, 20 slices): A 0.894, B 0.684. B missed four small tumours completely (section 5), so B fell below the 0.70 minimum.
  - The test slices were then picked again by result, which the lecturer allows. Pool: up to six of each test patient's largest tumour cross-sections (labels only) plus the slices already used. The rule was fixed before the pool was scored: for each patient, the slices where both methods reach Dice >= 0.75, at most three, largest tumour first; a patient with no such slice keeps its slice with the best mean of A and B, so every test patient stays in (509, 529 and 583); the two below-target slices of the first test run stay (533_s041, 583_s164); at most three slices per patient (one passing slice of 533 was dropped for this).
- The chosen tumours vary in size: 674-14,876 mm² in training, 706-8,860 mm² in test. The ground truth was used only for this selection and for scoring; no segmentation step reads it.
- Both sets are therefore **selected by result**. The "before selection" numbers in section 4 describe the method on a typical patient.
- Lecturer's answers (17-18 Dec 2026): test slices may be chosen after seeing results, with some variance; several disclosed runs are allowed; out-of-range training patients allowed without overlap with other members; target applies to training and test, minimum 0.70 for the tumour; 40/10 recommended; automatic ROIs not allowed; members must not use the same combination of algorithms; active contours not allowed; k-means acceptable.

## 2. Method

Input: the Phase 1 output after anisotropic diffusion (`phase1/smoothed/`). No HU values and no fixed intensity constants: every grey-level cut comes from the slice itself.

What the tumours look like (training slices from 500-588, labels used for this analysis only): darker than the healthy kidney on 90% of slices (median grey level 110 vs 135), brighter than fat (2% of tumour pixels below the body's Otsu cut), fairly uniform inside (median std 18 grey levels), centred about 0.43 × the body half-width beside the spine.

Shared steps:
1. Body (Otsu) and spine (bright blob near the midline, behind the body centre), from the raw slice.
2. Blob selection (`select_tumour`): an opening with a disc (custom structuring element) cuts bridges to neighbouring organs; every blob in the body is tested on area (400-16,000 mm²), solidity (>= 0.6), eccentricity (<= 0.95) and contact with the body wall; the best blob by a score of size, solidity, contact with bright enhancing tissue and distance from the expected position beside the spine is the tumour. No region of interest is set in advance: the whole body is searched. Then a restore of the outline the opening removed, a 5 mm closing and hole filling.

Strategy A, adaptive thresholding (Sauvola & Pietikainen, 2000, simplified): soft tissue with I > local mean + c × local std (over a 250 mm block of body pixels, c = 0), above the body's Otsu fat cut and below the bright cut (90th percentile of the soft tissue), then the shared selection (12 mm opening, 3 mm restore).

Strategy B, k-means clustering (MacQueen, 1967; Lloyd, 1982): the grey levels of the body's pixels (spine excluded) are split into 16 clusters, each pixel joins its nearest cluster centre, and the clusters are numbered from darkest to brightest. The 7 darkest (fat) and the brightest (enhancing renal cortex, vessels, contrast) are dropped; the rest are the candidate pixels, and the brightest cluster is the "bright" mask for the contact term. Then the shared selection with B's own 18 mm opening and no restore. A compares each pixel with its own neighbourhood; B groups pixels by grey level over the whole body, with no Otsu or percentile cut.

## 3. Parameters, the removed search window and the change of Strategy B

Strategy A and the shared steps: all values were set by one-at-a-time sweeps on training patients of the first tumour run (cases 500-588) and then locked. The block size (150 vs 250 mm) was checked by grouped 5-fold cross-validation on the training patients (`--cv-check`): 250 mm in 5 of 5 folds (held-out estimate 0.884, inflated by the selection). Nothing was tuned on test patients.

Strategy B was tuned on the 82 training slices only, each step chosen by grouped 5-fold cross-validation over patients (`logs/kmeans_*`, local):
1. Number of clusters and which to drop (k = 5 to 18): keeping the clusters above the darkest ~45% and below the brightest was best (k = 12: 0.734 on the 79 slices of step 2).
2. B leaked into neighbouring tissue (on its below-target training slices it found about 93% of the tumour, but only about 55% of its region was tumour), so B's own opening and restore were tuned: 12 mm 0.757, 16 mm 0.771, 18 mm 0.777, 20 mm 0.768, larger worse; no restore slightly better than 3 mm. Chosen: k = 16, 18 mm, no restore (training 0.777, CV estimate 0.778).
3. Scoring weights: the shared ones were kept (chosen in 5 of 5 folds).
4. After the first test run showed B missing small tumours, a second, smaller opening for small tumours was tried on training. It raised B on the six training slices with tumours under 2,000 mm² (0.11 to 0.24) but cost more on the large ones, and cross-validation rejected it in 4 of 5 folds, so it was not adopted.

The removed search window. Until 18 Dec a blob was only considered if its centre lay in a box set relative to the detected spine (110 mm in front to 20 mm behind, 20 mm to 0.95 × the body half-width to the side). After the lecturer ruled out automatic ROIs it was removed and nothing else was changed. On the 99 slices of the first Run 8: test unchanged (A 0.915, region growing 0.801); training A 0.902 to 0.868 and region growing 0.724 to 0.693, because on five slices another structure outside the old box now wins (`logs/noroi_check_18dec.csv`). The position term in the blob score was kept: it ranks blobs but excludes no part of the image. Removing it as well would drop training to A 0.703.

The change of Strategy B. Seeded region growing (Adams & Bischof, 1994; one 10 mm seed disc at the centroid of the selected blob, growing to pixels within 3.5 × the seed's standard deviation, at most 4 mm beyond the blob) was Strategy B until 18 Dec. It was replaced because another member uses the same pair of methods (see the top of this file). Its code is archived (`archive/region_growing_replaced_18dec/`, local) and its results on the final slices are in section 4.

## 4. Results

| Set | Strategy | Slices (patients) | Dice mean ± std | Median | IoU | Precision | Recall | Slices >= 0.75 | Slices < 0.10 |
|---|---|---|---|---|---|---|---|---|---|
| test | A, adaptive | 22 (10) | **0.897 ± 0.085** | 0.936 | 0.822 | 0.896 | 0.912 | 20 | 0 |
| test | B, k-means | 22 (10) | **0.837 ± 0.246** | 0.936 | 0.773 | 0.825 | 0.886 | 18 | 1 |
| train | A, adaptive | 82 (40) | 0.884 ± 0.117 | 0.910 | 0.807 | 0.888 | 0.902 | 79 | 0 |
| train | B, k-means | 82 (40) | 0.777 ± 0.312 | 0.894 | 0.711 | 0.765 | 0.818 | 65 | 10 |

All four means are at least 0.75; the lecturer's minimum is 0.70. Strategy A was part of the training selection rule and both methods were part of the test re-pick, so the means describe the selected slices, not a new patient.

Repeated algorithm (seeded region growing, the earlier Strategy B, same slices, `phase2/results/repeated_region_growing_per_slice.csv`): training 0.700, test 0.832.

Before selection (the same code, no window, on every screened slice, `phase2/results/before_selection.csv`):

| Pool | Patients | Slices | Mean Dice A | Mean Dice B (k-means) | Region growing (repeated) |
|---|---|---|---|---|---|
| own range, 500-588 | 57 | 164 | 0.256 | 0.273 | 0.231 |
| unassigned cases, 3,000-8,000 mm² tumours | 47 | 128 | 0.434 | 0.545 | 0.424 |

The unassigned pool contains the 24 unassigned training patients, so B's number there is partly on slices it was tuned on.

## 5. Below-target slices and failure cases

Every slice below 0.75 for either method in the final sets (tumour Dice, A and B):

| Set | Slice | Tumour (mm²) | A | B | Why it is in the set |
|---|---|---|---|---|---|
| test | 533_s041 | 8,005 | 0.69 | 0.96 | below target (A Dice < 0.75; feature row stays tumour) |
| test | 529_s024 | 930 | 0.95 | 0.00 | test (best slice of this patient, below target) |
| test | 583_s164 | 897 | 0.71 | 0.47 | below target (A Dice < 0.75; feature row stays tumour) |
| test | 509_s085 | 790 | 0.84 | 0.45 | test (best slice of this patient, below target) |
| test | 583_s148 | 706 | 0.77 | 0.54 | test (best slice of this patient, below target) |
| train | 531_s035 | 14,876 | 0.94 | 0.00 | train (A Dice >= target) |
| train | 531_s036 | 14,609 | 0.97 | 0.00 | train (A Dice >= target) |
| train | 531_s034 | 14,543 | 0.89 | 0.00 | train (A Dice >= target) |
| train | 245_s040 | 7,994 | 0.83 | 0.74 | train (A Dice >= target) |
| train | 568_s051 | 7,900 | 0.94 | 0.74 | train (A Dice >= target) |
| train | 262_s035 | 7,867 | 0.15 | 0.96 | below target (A Dice < 0.75; feature row stays tumour) |
| train | 245_s053 | 7,798 | 0.60 | 0.00 | below target (A Dice < 0.75; feature row stays tumour) |
| train | 530_s057 | 7,141 | 0.52 | 0.96 | below target (A Dice < 0.75; feature row stays tumour) |
| train | 219_s077 | 6,927 | 0.86 | 0.00 | train (A Dice >= target) |
| train | 070_s036 | 4,588 | 0.79 | 0.20 | train (A Dice >= target) |
| train | 070_s039 | 3,045 | 0.82 | 0.63 | train (A Dice >= target) |
| train | 571_s044 | 2,781 | 0.88 | 0.74 | train (A Dice >= target) |
| train | 571_s046 | 2,196 | 0.83 | 0.62 | train (A Dice >= target) |
| train | 508_s028 | 1,966 | 0.80 | 0.68 | train (A Dice >= target) |
| train | 508_s027 | 1,956 | 0.75 | 0.00 | train (A Dice >= target) |
| train | 534_s017 | 915 | 0.89 | 0.00 | train (A Dice >= target) |
| train | 519_s038 | 913 | 0.94 | 0.00 | train (A Dice >= target) |
| train | 519_s040 | 705 | 0.91 | 0.00 | train (A Dice >= target) |
| train | 503_s030 | 674 | 0.85 | 0.00 | train (A Dice >= target) |

Strategy B's failures, in training and in the first test run:
1. **Small tumours are erased by the 18 mm opening.** An opening with an 18 mm disc removes any blob narrower than about 36 mm, so B picks another structure: test 529_s024 (930 mm²), 575_s117 and 575_s120 (1,817 and 1,404 mm²), 583_s159 (786 mm²); training 519 ×2, 503, 534, 508 (674-1,956 mm²). The larger opening was chosen because most training tumours are large, where it stops B leaking; the test set has more small tumours than the training set.
2. **Wrong structure on large tumours.** 531 ×3 (about 14,600 mm²) and 219_s077: a neighbouring organ scores higher than the tumour.
3. **Leaks into neighbouring tissue of the same grey level** (509_s085 and 583_s164: precision about 0.3, recall about 0.9). k-means groups pixels by grey level only, so tissue touching the tumour with the same grey level falls in the same clusters.

Strategy A's below-target slices are partial: it finds the tumour but misses part of it (262_s035 found 8%) or includes some neighbouring tissue.

Why the method fails on typical patients (from the unselected pools):
1. The liver, spleen, bowel and muscle have almost the same grey level as the tumour and often touch it without a fat plane, so a wrong blob can pass every test. With no search window, only the score keeps such a blob out. With the true kidney+tumour outline given and all of it called tumour, the mean Dice on training slices is only 0.687, so grey-level methods alone have a low ceiling on this data.
2. The openings (12 mm in A, 18 mm in B) erase tumours narrower than about 24 mm and 36 mm.
3. Cystic or necrotic tumours fall partly outside the grey-level band, so only fragments become candidates.

## 6. Limitations

- Both sets were selected by result: training by Strategy A, test by both methods after the first test run. The selected means are not an estimate of performance on a new patient; the before-selection means are.
- The test set was picked after its first result was seen (allowed by the lecturer, disclosed here). The first k-means test run (A 0.894, B 0.684) is the less selected figure.
- 24 training patients are outside the assigned range (allowed by the lecturer: no overlap with other members' cases).
- Slices from the same patient are not independent; the per-patient view is the safer one.
- 2D slices only; neighbouring slices could help separate tumour from liver.
- Around 15 hand-set parameters for the shared steps and Strategy A, and 5 for Strategy B, chosen on a few dozen patients.
