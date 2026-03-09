# Skin Lesion Classification with CNNs

## Overview

An automatic skin lesion diagnosis system using dermoscopic images. The goal is to classify lesions into three categories:
- `0` — Benign nevus
- `1` — Melanoma
- `2` — Seborrheic keratosis

Two CNN approaches are implemented and submitted as separate challenge categories: a **custom DenseNet-inspired architecture** and a **fine-tuned EfficientNet-B3**.

## Dataset

Images and segmentation masks are stored under `data/`, with labels in `dermoscopyDBtrain.csv`. Each CSV row contains an image ID and a class label.

```
data/
├── images/          # Dermoscopic images (.jpg)
├── masks/           # Lesion segmentation masks (.png)
├── dermoscopyDBtrain.csv
└── dermoscopyDBtest.csv
└── dermoscopyDBval.csv

```

## Data Augmentation

Applied to the training set:

- CropByMask
- Rescale
- RandomCrop
- RandomHorizontalFlip
- RandomVerticalFlip
- ColorJitter

## Models

### Custom CNN (DenseNet-inspired)

A custom architecture with 3 dense blocks, each containing 4 densely connected convolutional layers adding 32 feature maps. Transition layers reduce feature dimensions to 64 between blocks.

**Selected hyperparameters after ablation:**
- Optimizer: SGD, lr=1e-3
- Loss: CrossEntropyLoss with label smoothing=0.1, class weights=(1.1, 1.0, 1.0)
- Scheduler: CosineAnnealingLR
- Epochs: 100
- Early stop: best validation AUC checkpoint

### Fine-tuned EfficientNet-B3

Pre-trained on ImageNet, with the classifier head replaced by:
`Linear(512) → ReLU → Dropout → Linear(→3)`

Two-stage training:
1. **Stage 1 (5 epochs):** Backbone frozen
2. **Stage 2 (5 epochs):** All layers unfrozen for full fine-tuning

## Results

| Model | Avg Train AUC | Avg Val AUC |
|---|---|---|
| Custom CNN | 0.9193 | 0.8325 |
| Fine-tuned EfficientNet-B3 | 0.9212 | **0.9330** |

## Technologies
- PyTorch
- Torch Vision
- Scikit-learn
- Numpy
- Pandas
- Matplotlib