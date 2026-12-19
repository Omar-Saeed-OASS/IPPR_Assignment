# Phase 2 — Kidney Segmentation

## Objective

Generate a binary mask of the kidneys using classical image processing on the anisotropic-diffusion output from Phase 1. Two segmentation strategies are implemented and compared.

## Automatic search regions

The algorithm locates a bright central landmark close to the expected spine position using Gaussian smoothing and spatial weighting. From that landmark, it estimates two elliptical kidney search regions. Their horizontal centers are offset by approximately 18.5% of the image width, and their vertical centers are shifted upward by 3.5% of the image height.

The region estimates come entirely from the enhanced image and fixed spatial parameters. The dataset reference masks are not used to position these regions or generate the segmentation.

## Strategy comparison

| Parameter | A — Adaptive local thresholding | B — Seeded region growing |
|---|---|---|
| Threshold or proposal generation | Gaussian-weighted local mean plus offset | Thresholded intensity proposals |
| Block sizes | 61, 81, 101 pixels | — |
| Offsets | 2, 5, 10 grayscale levels | — |
| Intensity floors | 65, 100, 140 | 65 to 215, step 15 |
| Seed and connectivity | Connected components, 8-connected | Component centroid, 8-connected |
| Growing tolerance | — | Lower 100, upper 120 |
| Initial opening size | 3 | 5 |
| Closing size | 11 | 9 |

Strategy A creates locally thresholded regions at several scales and intensity floors. Strategy B forms candidate regions, selects a seed near each component centroid, and grows the region using a fixed intensity range around the seed. Both operate on 8-bit grayscale values.

## Morphology and candidate selection

The custom structuring element uses the condition abs(x) + abs(y) <= 1.5r + 0.5, where r is the kernel radius. Opening removes small regions, closing connects nearby boundaries, and hole filling completes enclosed regions. After cleanup, a candidate must have an area from 600 to 12,000 pixels.

Candidate scores are weighted combinations of six measurements.

| Measurement | Role |
|---|---|
| Location | Favors candidates near the estimated kidney center |
| Size | Favors plausible area around a nominal 3,900 pixels |
| Compactness | Measures shape regularity using area and perimeter |
| Local contrast | Measures the difference between inner and outer boundary neighborhoods |
| Border contact | Penalizes candidates that touch the search-region boundary |
| Brightness | Measures mean candidate intensity |

Strategy A uses weights [2, 0.5, 0.5, 2, -1, 0.5]. Strategy B uses [2, 0.5, 1, 2, -1, 0.5]. The highest-scoring candidate in each search region is retained, and the two predictions are combined into one mask. These are fixed heuristics, not class probabilities.

## Experimental results

The reference kidney is defined by KiTS class ID 1. Dice is twice the intersection of the predicted and reference masks divided by their combined areas. IoU is the intersection divided by the union. All original cases in each split are included in the reported means.

| Strategy | Training Dice (35 cases) | Training IoU | Testing Dice (15 cases) | Testing IoU |
|---|---:|---:|---:|---:|
| Adaptive local thresholding | 87.74% | 79.08% | 75.60% | 68.15% |
| Seeded region growing | 86.39% | 77.57% | 78.60% | 71.52% |

Adaptive thresholding is the default because it achieved the higher training Dice. The same choice is applied to the testing split. Although region growing produces the higher testing mean, the selected method is not switched based on those test outcomes.

The selected method achieves 84.10% overall mean Dice. On the testing split, 11 of 15 cases individually reach a Dice of at least 75%.

## Limitations

The automatic regions and area ranges assume an axial abdominal image with broadly similar positioning, scale and visible anatomy. Changes in orientation, kidney size, tumour burden or nearby structures can reduce segmentation quality. In particular, `case_00113` achieves zero Dice and `case_00122` achieves approximately 11.84% Dice. Both remain in the segmentation evaluation.

The implementation depends on automatic image-derived search regions. Its use should be consistent with the lecturer's final ROI guidance. Strategy names and details should also be checked against the group's algorithm allocation.

## Pipeline output

`phase2.segment(enhanced_image, method="adaptive")` returns a Boolean kidney mask. `phase2.compare_methods(enhanced_image, kidney_reference)` exposes both strategies with their Dice and IoU for evaluation.
