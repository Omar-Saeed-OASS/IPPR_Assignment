| Split | Strategy | Slices (patients) | Tumour Dice mean ± std | Median | IoU | Precision | Recall | Slices >= 0.75 | Slices < 0.10 |
|---|---|---|---|---|---|---|---|---|---|
| test | A_adaptive | 22 (10) | 0.897 ± 0.085 | 0.936 | 0.822 | 0.896 | 0.912 | 20 | 0 |
| test | B_kmeans | 22 (10) | 0.837 ± 0.246 | 0.936 | 0.773 | 0.825 | 0.886 | 18 | 1 |
| train | A_adaptive | 82 (40) | 0.884 ± 0.117 | 0.910 | 0.807 | 0.888 | 0.902 | 79 | 0 |
| train | B_kmeans | 82 (40) | 0.777 ± 0.312 | 0.894 | 0.711 | 0.765 | 0.818 | 65 | 10 |
