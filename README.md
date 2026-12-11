# cv-XXX-skin-lesion: skin-lesion classification under class imbalance com 404

**Author:** [Your name] &middot; **Project code:** CV-XXX &middot; **Study:** [Your study programme]

## Problem
Classify dermoscopic images into seven lesion types (AKIEC, BCC, BKL, DF, MEL, NV, VASC) when the classes are heavily imbalanced (NV : DF = 58.3 : 1).
Success = higher macro-F1 than a handcrafted-feature baseline on one untouched test set; balanced accuracy and melanoma (MEL) recall are secondary metrics.

## Data
- **Dataset:** HAM10000, Tschandl, Rosendahl, Kittler (2018), *Sci. Data* 5:180161, [doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T), licence CC BY-NC 4.0.
- **Archive used:** the 64x64 JPEG version, 172 MB, link: **[paste the link of the archive you downloaded]** (set it as `DATA_URL` in `data/download_data.py`).
- **Size:** 10,015 real images in 7 classes (21 MB unpacked). The archive also holds 110,760 synthetic images (augmented, denoised, normalized); they are **not used** (collapsed or untraceable to their source images, risk of test leakage).
- **Split:** stratified 80/20 hold-out, seed 42 (8,012 train / 2,003 test). Model selection uses cross-validation on the training set only; the test set is used once. The split is at image level; put `HAM10000_metadata.csv` in `data/` to split by `lesion_id` instead.
- The dataset is never committed (`data/raw/` is git-ignored); `data/download_data.py` only fetches and unpacks it.

## How to run (fresh clone to final table)
```
git clone https://github.com/[user]/cv-XXX-skin-lesion.git
cd cv-XXX-skin-lesion
pip install -r requirements.txt
python data/download_data.py --url <archive link>      # or: --zip <path to archive.zip>
python src/prepare_data.py                             # class counts and split sizes
python src/train.py --classical                        # baselines, 3-fold CV (about 4 min on 1 CPU core)
python src/train.py --cnn                              # ResNet18 (about 35 min on 1 CPU core; resumes if interrupted)
python src/evaluate.py                                 # tables and figures in results/
python report/make_report.py --name "Your Name" --study "Your programme" --code CV-XXX --link https://github.com/[user]/cv-XXX-skin-lesion
```
`results/cnn.pt` (45 MB, under the 50 MB limit) is committed, so `python src/evaluate.py` reproduces the table below without training.
Test chosen images: `python src/evaluate.py --images path/a.jpg path/b.jpg`.

## Results
Hold-out test set, n = 2,003.

| Method | Accuracy | Balanced acc. | Macro F1 (95% CI) | ROC-AUC | MCC | MEL recall |
|---|---|---|---|---|---|---|
| Majority class (always NV) | 0.669 | 0.143 | 0.115 (0.113-0.117) | 0.500 | 0.000 | 0.000 |
| Handcrafted features + SVM (baseline) | 0.787 | 0.624 | 0.637 (0.589-0.678) | 0.914 | 0.596 | 0.565 |
| ResNet18 CNN (ImageNet transfer) | 0.849 | 0.758 | 0.740 (0.699-0.773) | 0.963 | 0.713 | 0.659 |

![CNN confusion matrix](results/confusion_matrix.png)

Pipeline diagram: `results/pipeline.png` (also Figure 1 of the report).

Other outputs in `results/`: `per_class.csv`, `cv_table.csv` (9 baseline configurations), `training_curve.png`, `failures.png`, `metrics.json`.

## Report
[report/report.pdf](report/report.pdf) (2 pages); Word copy: [report/report.docx](report/report.docx).

## Reproducibility
All seeds are 42 (split, resampling, forests, bootstrap, CNN). `train.py --cnn` resets the augmentation random stream at every epoch, so an interrupted and an uninterrupted run agree. Tested with the versions in `requirements.txt`; on other hardware or library versions the CNN numbers can differ in the third decimal.

## Citations and reused code
No code was copied from other repositories; I rely on these libraries and methods.
- Dataset: Tschandl et al. (2018), above.
- ResNet18: He et al. (2016), torchvision implementation; ImageNet weights `resnet18_a1_0` from the timm release v0.1-rsb-weights (Wightman, Touvron, Jegou, 2021, "ResNet strikes back").
- Hair removal (DullRazor idea): Lee et al. (1997); colour constancy (Shades of Gray): Finlayson and Trezzi (2004); SMOTE: Chawla et al. (2002).
- scikit-learn, imbalanced-learn, scikit-image, OpenCV, PyTorch, matplotlib, ReportLab.
