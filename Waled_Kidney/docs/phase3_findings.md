# Phase 3 — Feature Extraction

## Objective

Describe the regions produced by Phase 2 using ten numeric features, ready for integration with the group classifier. The feature image is the 8-bit anisotropic-diffusion output from Phase 1.

All measurements are computed using the predicted kidney mask. The original reference mask is reserved for evaluation and optional reference labels.

## Feature definitions

Features are returned in the following order.

| Feature | Definition |
|---|---|
| `intensity_mean` | Mean grayscale value inside the predicted mask |
| `intensity_variance` | Population variance of the masked pixel values |
| `intensity_skewness` | Skewness of the intensity distribution |
| `area_ratio` | Number of predicted foreground pixels divided by the total image pixels |
| `circularity` | Area-weighted component circularity, using 4πA/P² |
| `solidity` | Area-weighted component area divided by convex-hull area |
| `glcm_contrast` | Local intensity variation |
| `glcm_homogeneity` | Concentration of co-occurrences near the matrix diagonal |
| `glcm_energy` | Square root of the sum of squared normalized co-occurrences |
| `glcm_correlation` | Linear dependence of gray levels in neighboring pixel pairs |

Shape measurements use 8-connected components, a boundary-based perimeter estimate, and a rasterized convex hull. For two kidneys, circularity and solidity are averaged using component areas as weights.

## GLCM settings

| Parameter | Value |
|---|---|
| Gray levels | 32 |
| Neighbor distance | 1 pixel |
| Directions | 0°, 45°, 90°, 135° |
| Co-occurrence matrix | Symmetric and normalized |
| Pair inclusion | Both pixels must be inside the predicted mask |
| Aggregation | Mean of available directional features |

The 8-bit intensities are quantized uniformly from 0–255 to 32 levels. Background pixel pairs outside the prediction are excluded.

## Integration and reference labels

The primary output of `phase3.extract_features(image, pipeline_mask)` is a dictionary containing the ten measurements. It can be converted directly to a one-row pandas DataFrame.

```python
import pandas as pd
from Waled_Kidney import run_pipeline

result = run_pipeline(raw_ct, original_mask)
feature_table = pd.DataFrame([result.features])
```

The optional `result.team_row(case_id)` method adds the case ID and reference label to match the shared 12-column format. It assigns kidney label 0 when more than 50% of the predicted pixels overlap KiTS class 1 and all ten measurements are finite. Unresolved cases receive a missing label. An empty prediction returns missing feature measurements.

The reference label and Dice are not classifier inputs. Use only the ten feature columns as predictors. Fit the feature normalization and classifier on the training split, and evaluate on the separate testing split.

## Validation

| Split | Pipeline cases | Previously accepted feature rows |
|---|---:|---:|
| Training | 35 | 35 |
| Testing | 15 | 14 |
| Total | 50 | 49 |

The new pipeline reproduces the numeric feature values of the 49 accepted records within floating-point precision. Unlike the earlier CSV export, the runtime pipeline retains all 50 results. The failed case `case_00113` is therefore still available with its prediction, reference, Dice and feature dictionary.

## Limitations and group integration

Feature values depend on segmentation quality, enhancement and the pixel grid. The area ratio is a relative image area and does not represent physical size. GLCM distance is measured in pixels rather than millimeters. The group should agree on image preprocessing, shape conventions and texture distance before combining kidney and tumour training features.

Missing or unresolved records must be handled explicitly in the classifier evaluation. Segmentation failures should still be reported, even if the corresponding features cannot be used for training. This implementation provides feature extraction and reference evaluation, leaving classifier training and prediction to the shared group module.
