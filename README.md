# Histopathologic Cancer Detection – ResNet-18 Mini-Project

This repository contains a PyTorch implementation of a binary image
classification model for the Kaggle competition
**Histopathologic Cancer Detection**.

## Project Overview

- **Task:** Binary image classification (tumor vs non-tumor)
- **Input:** 96×96 RGB histopathology patches (`.tif`)
- **Label:** 1 if the center 32×32 region contains any tumor tissue, else 0
- **Metric:** Area Under the ROC Curve (**AUC-ROC**)

I use:

- A custom `Dataset` to load `.tif` images by ID
- Data augmentation (random flips and rotations)
- Transfer learning with ImageNet-pretrained **ResNet-18**
- `BCEWithLogitsLoss` and **AUC-ROC** for evaluation
- A Kaggle-style prediction pipeline to generate `submission.csv`

## Files

- `cnn-cancer-detection-kaggle-mini-project.ipynb`  
  Main Jupyter notebook with:
  - Data loading & EDA  
  - Custom PyTorch `Dataset` and `DataLoader`s  
  - ResNet-18 transfer learning  
  - Training, validation, and AUC-ROC evaluation  
  - Kaggle submission generation

- `submission_resnet18_debug.csv`  
  Example Kaggle submission file produced by the notebook.

> **Note:** The raw Kaggle dataset
> (`histopathologic-cancer-detection/`) is **not** included due to size.
> Download it directly from Kaggle.

## Results

On a 5,000-image subset (4,000 train / 1,000 validation), training ResNet-18
for 5 epochs with frozen convolutional layers produced:

- **Validation AUC-ROC:** ~0.8231

Kaggle scores for this submission:

- **Public AUC-ROC:** ~0.8442  
- **Private AUC-ROC:** ~0.8059

- <img width="1145" height="185" alt="Screenshot 2025-11-21 at 7 55 03 PM" src="https://github.com/user-attachments/assets/18cc4b2d-2e25-4b9e-873f-1f914647e6db" />

These scores are consistent with the internal validation performance and show
that the model generalizes reasonably well to Kaggle’s hidden test set.
