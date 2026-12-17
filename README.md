# DermaMNIST: reproducibility, data leakage and calibration

Independent study. **Status: experiments run; write-up in progress.**

## Questions
1. Can the MedMNIST v2 ResNet-18 (28x28) DermaMNIST benchmark be reproduced?
2. How do results change on DermaMNIST-C, which removes lesion-level leakage?
3. How well calibrated are the predicted probabilities, and does temperature scaling help?
4. What image regions drive melanoma predictions (Grad-CAM)?

## Run
Open `dermamnist_study.ipynb` in Google Colab with a GPU runtime. Set `QUICK = False` for the full run.

## Results (mean of 3 seeds, test set)

| Metric | DermaMNIST | DermaMNIST-C |
|---|---|---|
| AUC (published) | 0.914 (0.917) | 0.942 (0.946) |
| Accuracy (published) | 0.737 (0.735) | 0.836 (0.825) |
| Majority-class accuracy | 0.669 | 0.773 |
| Balanced accuracy | 0.41 | 0.44 |
| Melanoma recall | 0.42 | 0.23 |
| ECE, raw -> temperature scaled | 0.048 -> 0.020 | 0.038 -> 0.026 |

### Same model (trained on original DermaMNIST), split by lesion overlap with train

| Metric | Lesion not in train or val (n=1232) | Lesion also in train (n=693) |
|---|---|---|
| Accuracy | 0.824 | 0.598 |
| Accuracy at the same class mix | 0.824 | 0.729 |
| Majority-class accuracy | 0.772 | 0.499 |
| Balanced accuracy | 0.445 | 0.365 |
| Melanoma recall (n=70 / 139) | 0.46 | 0.40 |
| ECE | 0.031 | 0.079 |

Test images whose lesion also appears in training were **not** easier for the model; accuracy on them was lower. Lesions photographed more than once are probably a harder, non-random subset, so this comparison is not causal and does not show that leakage is harmless.

### Controlled experiment: does lesion overlap raise test accuracy?

Same original test set. From the training set, remove either (a) the images whose lesion appears in test or (b) the same number of random images per class (825 images each). 3 seeds; 95% CI from a bootstrap over lesions.

| Accuracy on test subset | Full train | (a) no overlap | (b) random removal | (b) - (a), 95% CI |
|---|---|---|---|---|
| Lesion not in train or val (n=1232) | 0.824 | 0.826 | 0.828 | +0.002 [-0.009, 0.013] |
| Lesion also in train (n=693) | 0.598 | 0.570 | 0.587 | +0.018 [-0.006, 0.042] |

No clear effect of leakage on accuracy was detected: both intervals include zero. A small effect on the overlapping images cannot be ruled out. The interval reflects test-set sampling only, not the choice of random draw or training variance.

Melanoma recall varied a lot between training sets (0.46 full, 0.38 no overlap, 0.16 random removal on the clean subset). This was not tested for significance and needs more seeds and several random draws before any conclusion.

## Limitations
- The two datasets have different test sets, so their difference is not caused by leakage alone.
- Grad-CAM maps are very coarse at 28x28.
- Research exercise only, not a diagnostic tool.

## References
- Yang et al., MedMNIST v2, Scientific Data, 2023. https://medmnist.com/
- Abhishek et al., Investigating the Quality of DermaMNIST and Fitzpatrick17k, Scientific Data, 2025. https://doi.org/10.1038/s41597-025-04382-5
- DermaMNIST-C data: https://doi.org/10.5281/zenodo.11101337
- Source images: HAM10000 (CC BY-NC 4.0).
