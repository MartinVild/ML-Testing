# Steel Joint Prediction using Neural Networks

This repository contains Python scripts for training and evaluating a regression model to predict the plastic resistance of steel joints using features derived from cross-sectional geometry and material properties. The model is built using PyTorch and includes preprocessing, filtering, scaling, training, and visualization.

## Contents

- `LoadNearUnstiffenedEnd.py`: Script for generating data using IDEA StatiCa REST API
- `ML.py`: Main script for training and evaluating the regression model.
- `Functions.py`: Utility functions for data preprocessing, scaling, plotting, and model construction.
- `ML_evaluation.py`: Script to predict outputs based on set features using evaluation_model.pth
- `Reliability.py`: Script to assess reliability based on SAFEBRICTILE procedure
- `shap_analysis_model.py`: Script for creating shap_analysis.pkl
- `shap_analysis_model.py`: Script for generating SHAP graphs out of shap_analysis.pkl
- `Plots/`: Folder containing generated plots during training and evaluation.
- `requirements.txt`: Python dependencies required to run the scripts.

## Features

- Bulk numerical model calculations to generate a dataset
- Data filtering based on sparse bins
- Similitude-based scaling
- Custom loss function: Relative Squared Error
- Configurable neural network architecture
- Early stopping and learning rate scheduling
- Evaluation metrics: Bias and Coefficient of Variation (CoV)
- Visualization of training progress and prediction accuracy
- Reliability assessment using Eurocode procedures
- Explainability of machine-learned predictions by SHAP

## Usage

1. Place your dataset in Excel format as `WiTC_dataset.xlsx` in the root directory. The column on the right contains outputs. Other columns contain features.
2. Run the training script:

```bash
python ML.py
