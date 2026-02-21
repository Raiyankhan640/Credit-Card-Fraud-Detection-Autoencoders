# Credit Card Fraud Detection using Autoencoders

## Overview

This project implements an unsupervised anomaly detection system for credit card fraud using autoencoders in PyTorch. The model is trained to reconstruct normal transactions and identify fraudulent ones based on reconstruction error.

## Features

- Uses the [creditcard.csv](creditcard.csv) dataset (Kaggle: Credit Card Fraud Detection)
- Data preprocessing and scaling
- PyTorch-based autoencoder architecture
- Training and validation split
- Visualization of loss curves and reconstruction errors
- Threshold-based fraud detection
- Performance metrics: classification report, confusion matrix, ROC AUC
- Model saving for future inference

## Project Structure

- [credit_card_fraud_detection_autoencoders.ipynb](credit_card_fraud_detection_autoencoders.ipynb): Main notebook with code, training, evaluation, and visualizations
- [creditcard.csv](creditcard.csv): Dataset file (not included due to size restrictions)
- [creditcard_autoencoder.pth](creditcard_autoencoder.pth): Saved PyTorch model weights
- [README.md](README.md): Project documentation

## Installation

1. Clone the repository and navigate to the project directory.
2. Install dependencies:
	```
	pip install torch torchvision matplotlib pandas numpy scikit-learn
	```
3. Download the dataset (`creditcard.csv`) from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud) and place it in the project folder.

## Usage

Open the notebook [credit_card_fraud_detection_autoencoders.ipynb](credit_card_fraud_detection_autoencoders.ipynb) and run the cells sequentially:

- Data loading and preprocessing
- Model definition and training
- Evaluation and visualization
- Model saving

## Results

- The autoencoder learns to reconstruct normal transactions.
- Fraudulent transactions are detected based on high reconstruction error.
- Performance metrics are displayed in the notebook.

## License

This project is for educational and research purposes. Please check the dataset license before commercial use.

## References

- [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)

## Dataset

The dataset used in this project is the [Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) available on Kaggle. It contains transactions made by credit cards in September 2013 by European cardholders. The dataset is highly imbalanced, with the positive class (frauds) accounting for only 0.172% of all transactions.

### Features
- **Time**: Number of seconds elapsed between this transaction and the first transaction in the dataset.
- **Amount**: Transaction amount.
- **V1-V28**: Principal components obtained with PCA.
- **Class**: Target variable (0 for normal transactions, 1 for fraud).
