![Sugarcane Leaf Disease Hybrid Model](docs/cover.svg)

# Sugarcane Leaf Disease Hybrid Model

A hybrid CNN + Vision Transformer pipeline for sugarcane leaf disease classification, with Optuna tuning, cross-validation and Grad-CAM/LIME explainability.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-2E4A62?style=flat-square)

## Overview

Crop disease caught early means less yield lost. This project builds a hybrid deep-learning model that classifies sugarcane leaf images, implemented as a single end-to-end Python pipeline (`sugarcane_pipeline.py`, ~1,600 lines) covering data preparation, training, hyperparameter tuning, evaluation, cross-validation and explainability figures for a research paper.

## Model architecture

- **CNN branch** — EfficientNetB4 (ImageNet-pretrained) with a Squeeze-and-Excitation (SE) block
- **Vision Transformer branch** — custom patch embedding (`Patches`, `PatchEncoder`) and transformer encoders with multi-head attention
- **Cross-attention fusion** — CNN feature maps and ViT tokens are fused via cross-attention before the classification head

## Key features

- **Dataset handling** — downloads the Kaggle sugarcane dataset (`ingjuanquevedo/sugarcane-smut-dataset`) via `kagglehub`, removes exact duplicates by MD5 hash, then a stratified 70/15/15 train/val/test split with balanced class weights
- **Hyperparameter tuning** — Optuna study (MedianPruner) over dense units, dropout, learning rate and optimizer; best weights saved as `best_efficientnet_b4.keras`, with a `FORCE_RETRAIN=1` switch to retrain
- **Two-stage training** — initial training followed by fine-tuning, with early stopping, learning-rate reduction and model checkpointing
- **Evaluation** — classification report, confusion matrix, ROC-AUC, precision–recall/AP, F1 per class, MCC and Cohen's kappa, plus stratified k-fold cross-validation
- **Explainability** — Grad-CAM (EfficientNet branch) and LIME grids, generated per class for paper figures
- **Supporting checks** — `check_overlap.py` (train/test leakage), `check_optuna.py` (tuning setup) and `export_architecture.py` (architecture export)

## Tech stack

- **Language:** Python
- **Deep learning:** TensorFlow / Keras (EfficientNetB4)
- **ML & metrics:** scikit-learn
- **Tuning:** Optuna
- **Explainability:** Grad-CAM, LIME (`lime`, `scikit-image`)
- **Data & plots:** NumPy, pandas, Matplotlib, Seaborn, Kagglehub

## Project structure

```text
Sugarcane-Leaf-Disease-Hybrid-Model/
├── sugarcane_pipeline.py   # Main hybrid-model training/evaluation pipeline
├── export_architecture.py  # Model-architecture export
├── check_overlap.py        # Train/test overlap (leakage) check
├── check_optuna.py         # Optuna tuning-setup check
└── run_log.txt             # Recorded pipeline run output
```

## Getting started

```bash
git clone https://github.com/shouvikofficial/Sugarcane-Leaf-Disease-Hybrid-Model.git
cd Sugarcane-Leaf-Disease-Hybrid-Model
```

There is no pinned `requirements.txt` yet, so install the libraries imported at the top of `sugarcane_pipeline.py` (TensorFlow, scikit-learn, Optuna, Kagglehub, LIME, scikit-image, pandas, NumPy, Matplotlib, Seaborn), then run:

```bash
python sugarcane_pipeline.py
```

The pipeline downloads the dataset itself via Kagglehub. Run `check_overlap.py` and `check_optuna.py` beforehand to validate data splits and the tuning setup.

## Author

**Shouvik Dhali** — CSE graduate, research & development

- GitHub: https://github.com/shouvikofficial
- Portfolio: https://shouvikdhali.vercel.app/
- LinkedIn: https://www.linkedin.com/in/mehshouvik420
