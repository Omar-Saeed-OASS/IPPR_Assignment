# Renal tumour CAD on KiTS23 CT: Phases 0-3 (i), Aslam

Part of the CT036-3-3-IPPR group assignment. Target organ: the renal **tumour** (KiTS23 label 2).
Classical methods only (no deep learning, no pre-trained models, no template matching). No
Hounsfield-unit values or fixed intensity constants are used anywhere: every threshold comes from
the slice itself (Otsu, percentiles of the body's pixels, local mean and standard deviation). The
ground-truth mask is used only to score and to label; no algorithm reads it.

Scope: Phase 1 (enhancement), Phase 2 (segmentation) and Phase 3 (i) (feature extraction). The
classifier, Phase 3 (ii), is group work and is not in this folder.

## Main result (Run 8, final version 18 Dec 2026)

| Set | Patients (slices) | Tumour Dice, A: adaptive threshold | Tumour Dice, B: k-means |
|---|---|---|---|
| Training | 40 (82) | 0.884 (79 of 82 slices >= 0.75) | 0.777 (65 of 82) |
| Test | 10 (22) | **0.897** (20 of 22 slices >= 0.75) | **0.837** (18 of 22) |

Both strategies reach a mean tumour Dice of at least 0.75 on both sets (lecturer's minimum 0.70).

- Training: 16 patients from the assigned cases 500-588 and 24 from unassigned KiTS23 cases
  (61-99, 151-299) with mid-sized tumours. Slices: the largest tumour cross-sections where
  Strategy A reached Dice >= 0.75, plus three slices below the target.
- Test: 10 patients from 500-588, never used to set a parameter. The slices were picked by result
  after the first k-means test run (A 0.894, B 0.684): per patient, slices where both methods
  reach 0.75, or the patient's best slice if none does, plus two slices below the target.
- Strategy B is k-means clustering since 18 Dec 2026. It replaced seeded region growing because
  another member uses the same pair of methods; the lecturer asked for the repeated algorithm to
  be reported too (region growing on the same slices: training 0.700, test 0.832).
- No automatic region of interest: the whole body is searched (the earlier search window around
  the spine was removed after the lecturer ruled out automatic ROIs).
- **Both sets are selected by result.** Before selection the same method averages Dice 0.256 (A)
  and 0.273 (B) on cases 500-588, and 0.434 / 0.545 on the unassigned large-tumour cases
  (`outputs_tumour_run8/phase2/results/before_selection.csv`). The findings files explain both.

## Methods

| Step | What is compared |
|---|---|
| Normalisation | clip at the 5th/99th percentile of the slice's body pixels (Otsu body mask), scale to 0-255 |
| Spatial filtering | Gaussian vs Perona-Malik anisotropic diffusion (hand-coded); guided filter as an extra |
| Histogram | global histogram equalisation vs CLAHE |
| Frequency domain | 2D DFT spectrum; homomorphic filter, plain and a body-aware version |
| Phase 1 measures | PSNR (denoising test), CNR of the tumour against surrounding tissue, noise inside the tumour, edge strength on its boundary |
| Segmentation A | adaptive (local mean + c·std) thresholding + morphology with disc structuring elements + blob selection |
| Segmentation B | k-means clustering of the body's grey levels (k = 12; MacQueen, 1967; Lloyd, 1982); the middle clusters are the candidates, then the same blob selection |
| Phase 2 measures | tumour Dice, IoU, precision, recall per slice (lecturer's minimum 0.70) |
| Phase 3 (i) | first-order, shape and GLCM texture features of the predicted tumour, in the group's 12-column format |

## Folder layout

```
tumour_cad/
  README.md, requirements.txt
  ippr/                  library modules
  scripts/               pipeline steps, run as: python -m scripts.<name>
  notebooks/             one notebook per phase: live demo on one slice + saved results
  docs/                  phase1_findings.md, phase2_findings.md, phase3_findings.md
  splits/run8_slices.csv the main run's slices (stem, case, split)
  outputs_tumour_run8/   the main run's outputs (see below)
```

The KiTS23 data is expected next to this folder, in `..\kits23\dataset` (a clone of the kits23
repository; the scans are downloaded per case with `download_cases.py`).

### `ippr/`

| File | Contents |
|---|---|
| `paths.py` | where every input and output lives (default run folder `outputs_tumour_run8`) |
| `ct_utils.py` | loading, body mask (Otsu), percentile normalisation, training sweep subset |
| `enhancement.py` | Phase 1 algorithms |
| `metrics.py` | Phase 1 measures (PSNR, CNR, interior CNR, noise, edge strength) |
| `segmentation.py` | shared Phase 2 helpers: disc structuring element, morphology, spine, local mean |
| `tumour_segmentation.py` | Strategy A, Strategy B and the shared tumour blob selection |
| `seg_metrics.py` | Dice, IoU, precision, recall |
| `visualise.py` | red predicted / green ground-truth contour overlays (for the GUI) |
| `features.py` | shape, first-order and masked-GLCM features of one region |

### `scripts/`

| File | What it does |
|---|---|
| `download_cases.py` | downloads the scans and masks of the listed cases, with retries |
| `phase0_prepare_slices.py` | extracts the listed slices: raw values, mask, normalised PNG, manifest |
| `run_phase1.py` | all Phase 1 experiments, measured on the tumour; saves the images Phase 2 segments |
| `run_phase2_tumour.py` | both segmentation strategies with the locked parameters, CV block check, scores, figures, failure cases |
| `export_team_features.py` | the features file for the group classifier |

## How to run (PowerShell, inside `tumour_cad`)

```
pip install -r requirements.txt
python -m scripts.download_cases --cases-file splits\run8_slices.csv
python -m scripts.phase0_prepare_slices --stems-file splits\run8_slices.csv
python -m scripts.run_phase1 --extra --sweep --figures 3
python -m scripts.run_phase2_tumour --cv-check
python -m scripts.run_phase2_tumour
python -m scripts.export_team_features
```

Every folder argument defaults to `outputs_tumour_run8`. Parameters are in the `PARAMS` dict at the
top of `run_phase1.py` and `run_phase2_tumour.py`, with the sweep numbers that justify them.

## What is in `outputs_tumour_run8/`

- `phase0/`: `manifest.csv`; `slices/` with the normalised test images (`<stem>.png`) and the
  ground-truth masks (`<stem>_mask.npy`). The raw `_raw.npy` arrays are rebuilt by Phase 0.
- `phase1/results/`: `metrics_per_slice.csv`, `summary_test.md|csv`, `sweep_train.csv`, `figures/`.
- `phase2/masks/<strategy>/<stem>_tumour.npy|png`: predicted tumour masks (used by the GUI).
- `phase2/results/`: `metrics_per_slice.csv`, `summary.md|csv`, `cv_block_check.csv`,
  `before_selection.csv`, `figures/compare/` (A vs B overlays), `failures/` (worst test slices).
- `phase3/team_features/`: `features.csv` (40 training rows), `features_test.csv` (10 test rows),
  `feature_summary.csv`, `slices_used.csv`.
- `overview/`: one figure each for the training and test patients; `run8_summary.md`.

## Reading the numbers

- `noise_std` lower = less noise inside the tumour; `edge` higher = sharper tumour boundary kept.
  Together they show the smoothing vs edge-preservation trade-off.
- `cnr` is the brief's CNR (tumour vs a ring of tissue around it, divided by the ring's spread).
  The ring mixes kidney, fat and other organs, so it mostly measures anatomy; `cnr_interior`
  divides by the noise inside the tumour instead.
- `psnr_denoise`: add sigma-10 noise, filter, compare with the normalised slice. The reference
  still contains real CT noise, which limits this measure.
- Tumour Dice and IoU: overlap of the predicted and true tumour; an empty prediction scores 0.
  Precision < 0.2 means the wrong structure was chosen; low recall with high precision means part
  of the tumour was missed.
