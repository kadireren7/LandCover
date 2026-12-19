# LandCover

Land cover classification of Sentinel-2 satellite images with a pretrained ResNet-18 (PyTorch), plus a simple Streamlit application for predictions.

## Project Overview

The goal is to classify satellite images into land cover types automatically. A ResNet-18 pretrained on ImageNet is fine-tuned on five classes of the EuroSAT RGB dataset (transfer learning). No new architecture is proposed; only the final layer is replaced to output five classes.

| File | Purpose |
|---|---|
| `prepare.py` | Moves the downloaded images into one folder per class |
| `dataset.py` | Loads the five classes, applies transforms, splits 70/15/15 (seed 42) |
| `model.py` | Creates ResNet-18 with ImageNet weights and a 5-class output layer |
| `train.py` | Trains the model and saves the best one by validation accuracy |
| `evaluate.py` | Computes test metrics and saves plots to `results/` |
| `app.py` | Streamlit interface with Classification and Performance pages |

## Dataset and Classes

EuroSAT RGB contains 27,000 images (64x64 pixels) in 10 classes. This project uses 14,500 images from five classes:

| Label | Class | Description | Images |
|---|---|---|---|
| 0 | AnnualCrop | Annual crops | 3,000 |
| 1 | Forest | Forest | 3,000 |
| 2 | Industrial | Industrial area | 2,500 |
| 3 | Residential | Residential area | 3,000 |
| 4 | SeaLake | Sea and lake | 3,000 |

Split: 10,150 training, 2,175 validation, 2,175 test images.

## Model Architecture

- ResNet-18 from `torchvision`, ImageNet pretrained weights
- Final fully connected layer: `nn.Linear(512, 5)`
- All layers are fine-tuned
- Input: 224x224 RGB, ImageNet normalization
- Training: 10 epochs, batch size 32, Adam, learning rate 0.0001, CrossEntropyLoss

## Test Results

Results on the 2,175 test images (macro average over classes):

| Metric | Value |
|---|---|
| Accuracy | 99.45% |
| Sensitivity | 99.44% |
| Specificity | 99.86% |
| F1 Score | 99.43% |
| Macro AUC-ROC | 0.99995 |

2,163 test images were classified correctly and 12 incorrectly. Per-class metrics, the confusion matrix, ROC curves and training curves are in `results/`.

These results come from a single random split of five well-separated classes, so they are not directly comparable to 10-class EuroSAT results.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

A CUDA-enabled PyTorch build is required for training and evaluation (`train.py` and `evaluate.py` use the GPU). The Streamlit application also runs on CPU.

Download the EuroSAT RGB dataset, place all images in `data/Dataset`, and run:

```bash
python prepare.py
```

## Training

```bash
python train.py
```

The best model is saved to `models/resnet18.pth` and the training history to `results/training_history.csv`.

## Evaluation

```bash
python evaluate.py
```

This writes `test_metrics.csv`, `class_metrics.csv`, `confusion_matrix.png`, `roc_curves.png`, `accuracy.png` and `loss.png` to `results/`.

## Running the Streamlit Application

```bash
streamlit run app.py
```

Upload a satellite image on the Classification page to see the predicted class and class probabilities. The Performance page shows the test metrics and plots.

## Dataset Source

- P. Helber, B. Bischke, A. Dengel and D. Borth, "EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification," IEEE JSTARS, vol. 12, no. 7, pp. 2217-2226, 2019. DOI: 10.1109/JSTARS.2019.2918242
- Dataset repository: https://github.com/phelber/EuroSAT (images were downloaded from Kaggle)
