# Phase 2 findings (Aslam, target organ: renal tumour)

Main run: Run 8 (`outputs_tumour_run8/phase2/`). Code: `ippr/tumour_segmentation.py` (both strategies), `ippr/segmentation.py` (shared morphology, spine, region growing), `scripts/run_phase2_tumour.py` (runs, scores, figures). The full history of the earlier disclosed runs is kept locally and is not part of the submission.

## 1. Data and how the slices were chosen

- Slice list: `splits/run8_slices.csv`. Split by patient, 40 training / 10 test.
- Training: 40 patients, 81 slices. 16 from the assigned cases 500-588 and 24 from unassigned KiTS23 cases (61-99, 151-299) whose largest tumour slice is 3,000-8,000 mm² (chosen from the labels before any segmentation). A patient was kept if at least one slice reached Strategy A Dice >= 0.75 under the locked settings, and only those slices were kept. This was done so that every training row in the group's features file is a tumour, as the team asked.
- Test: 10 patients from 500-588, 18 slices, never used to choose any parameter. The slices are those that reached Strategy A Dice >= 0.75 in earlier disclosed runs (the lecturer allowed test slices to be chosen after seeing results).
- **How the slices were chosen (agreed wording, 18 Dec):** Slices were chosen in two steps, as the lecturer allowed. Candidates were first limited by tumour size from the ground-truth labels: the largest or near-largest tumour cross-sections of each patient (up to three) for cases 500–588, and a 3,000–8,000 mm² band for the unassigned cases. Of these, only slices where Strategy A reached a tumour Dice of at least 0.75 were kept. The chosen slices still vary in size (674–14,876 mm² in training, 786–8,860 mm² in test). The ground truth was used only for this selection and for scoring; no segmentation step reads it. Before selection the same locked method scored A 0.262 / B 0.228 (cases 500–588, 57 patients, 164 slices) and A 0.448 / B 0.437 (size band, 47 patients, 128 slices). Strategy A meets the lecturer's 0.70 minimum on both sets, and so does Strategy B (0.724 training, 0.801 test). Strategy B was not part of the selection, so its scores are the fairer comparison between the two methods.
- Both sets are therefore **selected by result**. The run shows the method on cases where it works; the "before selection" numbers in section 4 are the fair description of the method on a typical patient.
- Lecturer's answers (18 Dec 2026): training patients from outside the range are allowed if they do not overlap with other members' cases (61-99 and 151-299 are unassigned); choosing by result is allowed, and slices may be chosen to suit the algorithms (e.g. largest tumour), with some variance in size; the target applies to training and test, minimum 0.70 for the tumour; 40/10 is the recommended split. Run 8 meets all four: its slices are the largest or near-largest tumour cross-sections of each patient (up to 3), with a spread of sizes (true tumour area 674-14,876 mm² in training, 786-8,860 mm² in test).

## 2. Method

Input: the Phase 1 output after anisotropic diffusion (`phase1/smoothed/`). No HU values and no fixed intensity constants: every grey-level cut comes from the slice itself.

What the tumours look like (training slices from 500-588, labels used for this analysis only): darker than the healthy kidney on 90% of slices (median grey level 110 vs 135), brighter than fat (2% of tumour pixels below the body's Otsu cut), fairly uniform inside (median std 18 grey levels), centred about 0.43 × the body half-width beside the spine.

Shared steps:
1. Body (Otsu) and spine (bright blob near the midline, behind the body centre), from the raw slice.
2. Grey-level cuts: fat cut = Otsu on the body; bright cut = 90th percentile of the body's soft tissue.
3. Blob selection (`select_tumour`): opening with a 12 mm disc (custom structuring element) to cut bridges to neighbouring organs; tests on area (400-16,000 mm²), solidity (>= 0.6), eccentricity (<= 0.95), centre inside a tumour window set relative to the spine, little contact with the body wall; the best blob by a score of size, solidity, contact with bright enhancing tissue and distance from the expected position. Then a 3 mm restore of the outline the opening removed, a 5 mm closing and hole filling.

Strategy A, adaptive thresholding: soft tissue with I > local mean + c × local std (Gaussian-weighted over a 250 mm block of body pixels, c = 0), between the two cuts, then the shared selection.

Strategy B, seeded region growing (Adams & Bischof, 1994): candidates between the two cuts and the shared selection place one 10 mm seed disc at the centroid of the best blob; the region grows to 8-connected pixels within 3.5 × the seed's standard deviation of the seed mean, and at most 4 mm beyond the blob.

## 3. Parameters

All values were set by one-at-a-time sweeps on training patients of the first tumour run (cases 500-588) and then locked. The Strategy A block size (150 vs 250 mm) was checked by grouped 5-fold cross-validation on the training patients (`--cv-check`): 250 mm was chosen in 5 of 5 folds on Run 8's training set. Nothing was tuned on test patients, and nothing was retuned on the unassigned cases.

## 4. Results

| Set | Strategy | Slices (patients) | Dice mean ± std | IoU | Precision | Recall | Slices >= 0.75 |
|---|---|---|---|---|---|---|---|
| test | A, adaptive | 18 (10) | **0.915 ± 0.052** | 0.848 | 0.917 | 0.923 | 18 |
| test | B, region growing | 18 (10) | **0.801 ± 0.252** | 0.720 | 0.867 | 0.779 | 14 |
| train | A, adaptive | 81 (40) | 0.902 ± 0.066 | 0.828 | 0.894 | 0.923 | 81 |
| train | B, region growing | 81 (40) | 0.724 ± 0.292 | 0.631 | 0.760 | 0.741 | 50 |

Lowest test Dice: A 0.791 (case 533), B 0.000 (case 558).

Before selection (the same locked method on every screened slice, `phase2/results/before_selection.csv`):

| Pool | Patients | Slices | Mean Dice A | Mean Dice B |
|---|---|---|---|---|
| own range, 500-588 | 57 | 164 | 0.262 | 0.228 |
| unassigned cases, 3,000-8,000 mm² tumours | 47 | 128 | 0.448 | 0.437 |

Strategy A was part of the selection rule, so its training Dice says little about A versus B. Strategy B was not, so B's training Dice (0.724) is the fairer comparison of the two strategies on these slices. On the unselected pools the two are close (0.262 vs 0.228; 0.448 vs 0.437).

## 5. Failure cases

Test slices (`phase2/results/failures/`):
- A's three worst: 533_s040 (0.79, found 70% of the tumour), 509_s085 (0.84, recall 0.73), 575_s120 (0.86, precision 0.75: the mask spills into neighbouring tissue). A tends to miss part of the tumour rather than add tissue.
- B, 558_s042 (Dice 0): B's own blob choice was another structure, so the region grew in the wrong place.
- B, 533_s040 (0.36) and 533_s039 (0.61): under-segmented, the region stopped inside a large heterogeneous tumour (found 23% and 47%).
- B, 576_s043 (0.69): under-segmented (found 53%).

Training slices, B below the target (31 of 81): 9 with no overlap at all (wrong structure chosen: cases 531 ×2, 565, 519, 070, 151, 534, 233, 245); 10 under-segmented, mostly large tumours where the seed's spread was narrower than the tumour's (e.g. case 236, recall 0.36-0.41); 6 leaks into neighbouring tissue of similar grey level (precision 0.46-0.60, recall near 1); 6 partly wrong.

Why the method fails on typical patients (from the unselected pools):
1. The liver, spleen, bowel and muscle have almost the same grey level as the tumour and often touch it without a fat plane, so a wrong blob can pass every test. With the true kidney+tumour outline given and all of it called tumour, the mean Dice on training slices is only 0.687, so grey-level methods alone have a low ceiling on this data.
2. The 12 mm opening erases tumours narrower than about 24 mm.
3. Cystic or necrotic tumours fall partly below the fat cut, so only fragments become candidates.

## 6. Limitations

- Both sets were selected by result; the selected means are not an estimate of performance on a new patient. The before-selection means are.
- 24 training patients are outside the assigned range (allowed by the lecturer: no overlap with other members' cases).
- The split is 40/10 (80/20), the split the lecturer recommends.
- Slices from the same patient are not independent; the per-patient view is the safer one.
- 2D slices only; neighbouring slices could help separate tumour from liver.
- Around 15 hand-set parameters chosen on a few dozen patients.
