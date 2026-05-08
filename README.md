
# Liver Cirrhosis Stage Prediction using Machine Learning

## Project Overview

This project predicts the stage of liver cirrhosis using patient clinical and biochemical data from the Mayo Clinic Primary Biliary Cirrhosis (PBC) study.

The objective is to build a reliable and interpretable machine learning system capable of classifying liver disease stages using structured healthcare data.

---

## Problem Statement

The goal is to classify liver cirrhosis into one of the following stages:

- Stage 1
- Stage 2
- Stage 3

This is treated as a multi-class classification problem.

---

## Dataset Features

The dataset includes:

- Demographic information
- Clinical observations
- Laboratory test values

Important features include:

- Bilirubin
- Albumin
- Platelets
- Prothrombin
- Copper
- Hepatomegaly

---

## Data Preprocessing

The following preprocessing steps were applied:

1. Removed duplicate records
2. Removed leakage columns:
   - N_Days
   - Status
3. Encoded categorical variables
4. Scaled features for Logistic Regression

---

## Models Used

### Logistic Regression
Used as a baseline linear model.

### Random Forest
Used to capture non-linear feature relationships.

### XGBoost
Used as the primary high-performance boosting model.

---

## Final Results

| Model | Accuracy |
|------|----------|
| Logistic Regression | ~53% |
| Random Forest | ~86% |
| XGBoost | ~89% |

Cross-validation mean accuracy:

89.5%

---

## Explainability

SHAP (SHapley Additive Explanations) was used to interpret the XGBoost model.

Top influencing features:

- Prothrombin
- Albumin
- Platelets
- Bilirubin
- Hepatomegaly

---

## Generated Outputs

The project generates:

- Confusion Matrix
- Feature Importance Plot
- SHAP Bar Plot
- SHAP Beeswarm Plot
- Saved Trained Model (.pkl)

---

## Project Structure

liver_cirrhosis_project/

│── liver_cirrhosis_model.py

│── README.md

│── requirements.txt

│── confusion_matrix.png

│── feature_importance.png

│── shap_bar_plot.png

│── shap_beeswarm_plot.png

│── liver_cirrhosis_xgboost.pkl

---

## Installation

Install dependencies:

pip install -r requirements.txt

---

## Run the Project

python liver_cirrhosis_model.py

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib
- Seaborn

---

## Conclusion

This project demonstrates a complete machine learning workflow including:

- Data cleaning
- Leakage handling
- Model training
- Cross-validation
- Explainability using SHAP

The final XGBoost model achieved strong performance while remaining interpretable and clinically meaningful.
