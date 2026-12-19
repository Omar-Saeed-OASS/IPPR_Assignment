# Group prototype: abdominal CT kidney & tumour CAD (KiTS23)

A self-hosted web app (Python/Flask back end, plain HTML/CSS/JavaScript front end). It runs each member's frozen pipeline on the shared test set.

## Run

```
pip install -r requirements.txt
python app/prepare_data.py      # once: downloads Aslam's and Omar's test cases, extracts their slices, copies Waled's
python app/server.py
```

## Test images per student

| Student | Test cases | Slices |
|---|---|---|
| Remy | KiTS23 440-449 (shared set, `data/shared/`) | `Remy code/reading.py`: 16-bit, min-max, no HU window |
| Aslam | his own test patients 509, 510, 529, 533, 543, 545, 558, 575, 576, 583 (`data/aslam/`); tumour slice = the largest-tumour slice of his test set (`aslam_tumour/splits/run8_slices.csv`), the slice his features file uses | same extraction as `reading.py` |
| Omar | KiTS23 50-59 (`data/omar/`) | his own extraction, `Omar code/extract_slices.py` (8-bit, HU-free) |
| Waled | his own test split, 15 cases (105-147) (`data/waled/`), copied from `Waled_Kidney/Kidney_Dataset/Testing` | his own 16-bit kidney slices; kidney slice only, no pixel spacing (his features do not need it) |

`prepare_data.py` downloads the CT volumes into `Remy code/dataset/` (git-ignored, about 5 GB). `Waled_Kidney/Kidney_Dataset/` is git-ignored in Waled's folder, so it must be copied onto the machine before Waled's set can be built.

Then open http://127.0.0.1:5000. The server takes about 15 s to start because it imports the libraries.

## What it does

1. **Choose a case, a student and a slice.**
   - Cases: the student's own test set (table above).
   - Slice: the kidney slice (largest kidney area) or the tumour slice (largest tumour area; for Aslam, the largest tumour among his test slices). It defaults to the slice of the student's organ.
2. **Run pipeline.** The app runs that student's chosen Phase 1 method and both Phase 2 algorithms (best and second best), validates the masks, extracts features from the best mask and calls the group classifier.
3. **Images.**
   - Original slice.
   - Phase 1 output.
   - Best mask and second-best mask.
   - Ground truth.
   - Overlays of each mask (red = predicted, green = ground truth) with their Dice.
4. **Tables.**
   - Mask validation: Dice, IoU, precision and recall for each algorithm.
   - The 10 extracted features.
   - The predicted class with its probabilities, next to the true class.
5. **All organs view.** The kidney and tumour masks of two students drawn on the same slice.
6. **Run all 10 cases.** Per-case Dice and classification for the selected student.
7. **Group classifier evaluation.** These are fixed offline results from training, not computed by the app:
   - accuracy, macro recall, macro specificity and macro F1;
   - the confusion matrix;
   - the per-class table;
   - the 5-fold CV model comparison.

**Deep link:** `/?case=case_00443&student=remy&slice=tumor&run=1` (add `&combined=1` for the all-organs view).

## Layout

```
app/
  server.py          Flask routes (/api/meta, /api/run, /api/combined, /api/batch) + static files
  core.py            shared: data loading, ground truth, Dice/IoU/precision/recall, overlays, classifier
  members/           one adapter per member, same interface; imports the member's own code:
    remy.py            Remy code/phase1, phase2, phase3/features.py
    aslam.py           aslam_tumour/ippr + scripts (locked PARAMS)
    omar.py            Omar code/kidney_pipeline_om.py
    waled.py           Waled_Kidney/phase1.py, phase2.py, phase3.py
  static/            index.html, style.css, app.js
  data/<set>/        images/, masks/ (labels 0-3), spacing.csv (pixel mm, NIfTI header; optional); sets: shared, aslam, omar, waled
  prepare_data.py    downloads and extracts the aslam and omar sets, copies the waled set
```

- **Data.** The slices come from `Remy code/reading.py`: min-max rescaled to 16 bit, with no HU window.
- **Classifier.** It is Omar's model, `Omar code/classification_outputs/phase4_best_model.joblib`, written by `Omar code/classifier_training.py` and loaded through `Omar code/inference.py`.

## Rules followed

- **Fixed settings.** Every setting is fixed from the members' experiments. Nothing is tuned on cases 440-449.
- **No ROI box is drawn.**
  - Remy's semi-automatic ROI is used internally and described in the method text.
  - The other members' methods are fully automatic.
- **Display contrast.** The "original slice" panel and the overlays use a display-only contrast stretch (P1-P99 of the body pixels). No pipeline reads this image.
- **No HU values and no deep learning.**
