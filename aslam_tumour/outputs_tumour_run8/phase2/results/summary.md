| Split | Strategy | Slices (patients) | Tumour Dice mean ± std | Median | IoU | Precision | Recall | Slices >= 0.75 | Slices < 0.10 |
|---|---|---|---|---|---|---|---|---|---|
| test | A_adaptive | 18 (10) | 0.915 ± 0.052 | 0.933 | 0.848 | 0.917 | 0.923 | 18 | 0 |
| test | B_region_growing | 18 (10) | 0.801 ± 0.252 | 0.913 | 0.720 | 0.867 | 0.779 | 14 | 1 |
| train | A_adaptive | 81 (40) | 0.902 ± 0.066 | 0.915 | 0.828 | 0.894 | 0.923 | 81 | 0 |
| train | B_region_growing | 81 (40) | 0.724 ± 0.292 | 0.821 | 0.631 | 0.760 | 0.741 | 50 | 9 |
