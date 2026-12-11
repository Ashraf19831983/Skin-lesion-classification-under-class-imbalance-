| Method | Accuracy | Balanced acc. | Macro F1 (95% CI) | ROC-AUC | MCC | MEL recall |
|---|---|---|---|---|---|---|
| Majority class (always NV) | 0.669 | 0.143 | 0.115 (0.113-0.117) | 0.500 | 0.000 | 0.000 |
| Handcrafted features + SVM (baseline) | 0.787 | 0.624 | 0.637 (0.589-0.678) | 0.914 | 0.596 | 0.565 |
| ResNet18 CNN (ImageNet transfer) | 0.849 | 0.758 | 0.740 (0.699-0.773) | 0.963 | 0.713 | 0.659 |
