# Waled — Kidney Processing Pipeline

This module performs kidney enhancement, segmentation and feature extraction on axial CT slices from KiTS. It is the kidney component of the IPPR group project. The group classifier is developed separately.

## Pipeline

```mermaid
flowchart TD
    A["Raw CT slice"] --> B["Phase 1: Enhancement"]
    B --> C["Phase 2: Kidney segmentation"]
    B --> D["Phase 3: Feature extraction"]
    C --> D
    C --> E["Dice evaluation"]
    F["Reference mask"] --> E
    D --> G["Feature dictionary and pipeline results"]
    E --> G
```

The phases communicate directly through NumPy arrays. No intermediate CSV files, image folders or ZIP exports are required for processing. The reference mask is used for evaluation, overlay rendering and optional reference labels, never for selecting the predicted kidney regions or computing their features.

## Files

| File | Purpose |
|---|---|
| `phase1.py` | Normalization, filtering and enhancement comparisons |
| `phase2.py` | Kidney segmentation and overlap metrics |
| `phase3.py` | Ten intensity, shape and texture features |
| `pipeline.py` | Runs the phases in order and returns five results |
| `kidney_io.py` | Reads images, masks and dataset cases |
| `overlays.py` | Separate and combined contour views |
| `requirements.txt` | Python dependencies |

## Run locally

Install the dependencies from the repository root.

```powershell
python -m pip install -r Waled_Kidney/requirements.txt
```

Place the original `Kidney_Dataset.zip` in `Waled_Kidney/data/`. An extracted dataset folder with the same structure is also supported. Keep dataset files and generated outputs local.

```powershell
python Waled_Kidney/pipeline.py --case case_00100
```

Run all testing cases with `--all --split Testing`. The command-line interface prints the features and Dice, and saves contour views under `Waled_Kidney/outputs/overlays/`.

## Integrate with the group application

```python
import pandas as pd
from Waled_Kidney import run_pipeline

result = run_pipeline(raw_ct, original_mask)
features, pipeline_mask, original_mask, raw_ct, dice = result

feature_table = pd.DataFrame([features])
views = result.overlays()
```

| Return value | Description |
|---|---|
| `features` | Dictionary of ten numeric feature measurements, in the agreed order |
| `pipeline_mask` | Boolean prediction for both kidneys |
| `original_mask` | Unmodified reference mask, retaining its class IDs |
| `raw_ct` | Unmodified input CT array |
| `dice` | Kidney Dice as a value from 0 to 1 |

The inputs may be 2D arrays or grayscale PNG paths. If a reference mask is unavailable, omit it. In that case, Dice and the returned reference are `None`, and processing still produces the prediction and features.

### Contour views

The red contour represents a predicted mask and the green contour represents its ground truth. The CT intensity range is scaled to 8-bit for display without changing the original array.

By default, the viewer displays each kidney side and both kidneys together. Supply the tumour prediction from the group tumour pipeline to obtain individual kidney and tumour views and a combined view.

```python
views = result.overlays(tumor_mask=tumour_prediction)
kidney_view = views["Kidney"]
tumour_view = views["Tumor"]
combined_view = views["All organs"]
```

All masks must refer to the same CT slice and the same pixel grid. The tumour reference uses KiTS label 2 in the original multiclass mask. The kidney module does not predict tumours.

## Verified results

| Split | Cases | Mean kidney Dice | Mean IoU |
|---|---:|---:|---:|
| Training | 35 | 87.74% | 79.08% |
| Testing | 15 | 75.60% | 68.15% |
| Overall | 50 | 84.10% | 75.80% |

The in-memory pipeline reproduced all 50 previously generated kidney masks and the 49 previously accepted feature records within floating-point precision. Failed cases remain available for review.

See the findings for [Phase 1](docs/phase1_findings.md), [Phase 2](docs/phase2_findings.md), and [Phase 3](docs/phase3_findings.md) for methods, parameters and evaluation details.
