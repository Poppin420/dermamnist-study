# Research log

## 17 December 2026

**1. Question and setup.** Reproduce the MedMNIST v2 ResNet-18 (28x28) DermaMNIST benchmark, compare with DermaMNIST-C, check calibration and Grad-CAM. Code checked on synthetic data before the real run.

**2. Google Drive saving.** Mounting Drive did not complete, so the run used local Colab storage.

**3. Main training.** 2 datasets x 3 seeds x 100 epochs on a T4 GPU. Published numbers reproduced (AUC 0.914 vs 0.917; DermaMNIST-C 0.942 vs 0.946).

**4. Observation.** Higher accuracy on DermaMNIST-C comes largely with a more nevus-heavy test set: the gain over the majority-class baseline is similar (about 6-7 points), and melanoma recall is lower (0.23 vs 0.42, noisy across seeds).

**5. Clean vs leaked, attempt 1 (pixel matching).** Matched 0 / 1227 images. Rejected.

**6. Attempt 2 (multi-scale pooled matching).** 1171 / 1227 matches, below the reliability thresholds. Rejected.

**7. Attempt 3 (image ids).** Used the split file published by Abhishek et al. to map every image to its lesion id; labels agree for all images. Leaked test images were harder, not easier (accuracy 0.60 vs 0.82; 0.73 at the same class mix). This comparison is confounded.

**8. Controlled experiment.** Same test set; remove from train the images whose lesion is in test, or the same number of random images per class (825 each); 3 seeds; bootstrap CI by lesion. Result: no clear effect. Accuracy on overlapping test images 0.587 (random removal) vs 0.570 (overlap removed), difference +0.018, 95% CI [-0.006, 0.042]; on other images +0.002 [-0.009, 0.013]. Melanoma recall was unstable and is left as an open question.
