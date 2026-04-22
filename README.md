# liver_cirrhosis_detection
Detecting Liver cirrhosis with ML
# Liver Cirrhosis Stage Prediction using Machine Learning

## Project Overview

This project focuses on building a machine learning system to predict the **histologic stage of liver cirrhosis (Stage 1, 2, or 3)** using patient clinical and biochemical data. The dataset originates from a long-term Mayo Clinic study on Primary Biliary Cirrhosis (PBC), making it a realistic and medically relevant use case.

The objective is not only to achieve high predictive performance but also to ensure **model reliability, interpretability, and real-world applicability**, which are critical in healthcare analytics.

---

## Problem Definition

The task is framed as a **multi-class classification problem**, where the goal is to predict disease stage based on:

* Patient demographics (Age, Sex)
* Clinical observations (Ascites, Hepatomegaly, Edema, Spiders)
* Laboratory measurements (Bilirubin, Albumin, Prothrombin, Platelets, etc.)

---

## Dataset Understanding

The dataset contains structured medical records with a mix of:

* **Numerical features**: Bilirubin, Albumin, Platelets, etc.
* **Categorical features**: Sex, Drug, Ascites, Edema, etc.
* **Target variable**: `Stage` (1, 2, 3)

### Key Considerations:

* Medical datasets often contain **strong feature interactions**
* Some variables may introduce **data leakage**
* Data quality issues like **duplicates** can significantly distort model performance

---

##  Data Preprocessing & Cleaning

### 1. Handling Duplicates

Initial exploration revealed a significant number of duplicate records, which led to artificially inflated model performance.

* Duplicates were removed to ensure **true generalization**
* This step reduced dataset bias and improved reliability

---

### 2. Handling Data Leakage

Two features were identified as problematic:

* `N_Days`: Represents survival duration (future information)
* `Status`: Encodes patient outcome (death/transplant)

These variables were removed because they:

* Contain **post-outcome information**
* Are not available at prediction time
* Can lead to **misleadingly high accuracy**

---

### 3. Encoding Categorical Variables

Categorical features were transformed into numerical format using encoding techniques to make them compatible with machine learning models.

---

### 4. Feature Scaling

* Applied for models like Logistic Regression
* Not required for tree-based models (Random Forest, XGBoost)

---

## ⚙️ Model Development

Three models were trained to compare performance:

### 1. Logistic Regression

* Baseline model
* Assumes linear relationships
* Useful for benchmarking

### 2. Random Forest

* Ensemble tree-based model
* Captures non-linear patterns
* Robust to noise and feature interactions

### 3. XGBoost

* Gradient boosting algorithm
* High performance on structured data
* Incorporates regularization to prevent overfitting

---

## Model Evaluation

### Final Performance (After Cleaning)

| Model               | Accuracy |
| ------------------- | -------- |
| Logistic Regression | ~53%     |
| Random Forest       | ~86%     |
| XGBoost             | ~89%     |

### Key Insights:

* Logistic Regression underperforms due to **non-linear relationships**
* Tree-based models significantly outperform due to their ability to capture **complex interactions**
* XGBoost provides the best balance of performance and generalization

---

##  Cross-Validation

To ensure robustness, **Stratified K-Fold Cross Validation (k=5)** was applied:

* Mean Accuracy: **~89.5%**
* Low variance across folds indicates **stable performance**

---

##  Model Interpretability using SHAP

To understand model behavior, SHAP (SHapley Additive Explanations) was used.

###  Global Feature Importance

<img width="926" height="731" alt="image" src="https://github.com/user-attachments/assets/b341ad59-41ce-42e1-8c6f-a45c2fc78ae8" />

---

###  Feature Impact Distribution

<img width="637" height="647" alt="image" src="https://github.com/user-attachments/assets/51d2e8a3-3de3-4b7b-975d-b4063e921a96" />

---

### Key Findings:

The model identified the following features as most influential:

* **Prothrombin** → Blood clotting ability (critical liver function indicator)
* **Albumin** → Protein synthesis capacity of liver
* **Platelets** → Decrease with cirrhosis progression
* **Bilirubin** → Indicator of liver damage
* **Hepatomegaly** → Physical enlargement of liver

---

### Clinical Interpretation:

* Higher **Prothrombin time** indicates impaired liver function
* Lower **Albumin levels** correspond to advanced disease stages
* Elevated **Bilirubin** reflects liver dysfunction
* Reduced **Platelets** suggest portal hypertension

These findings align closely with **real-world medical knowledge**, validating the model's credibility.

---

## Key Learnings

### 1. Importance of Data Quality

* Duplicate records can lead to severe overfitting
* Cleaning data is as important as model selection

---

### 2. Data Leakage Awareness

* Features containing future information must be removed
* Leakage can produce deceptively high performance

---

### 3. Model Selection Matters

* Linear models may fail in complex medical datasets
* Tree-based models excel in capturing interactions

---

### 4. Interpretability is Critical

* SHAP enables understanding of model decisions
* Essential for trust in healthcare applications

---

## Conclusion

This project successfully demonstrates an end-to-end machine learning pipeline for predicting liver cirrhosis stages with:

* **Robust performance (~89% accuracy)**
* **Strong generalization (validated via cross-validation)**
* **High interpretability (via SHAP analysis)**

The model not only performs well but also aligns with **clinical reasoning**, making it suitable for real-world applications.

---

## Future Improvements

* Hyperparameter tuning (GridSearch / Bayesian Optimization)
* Handling class imbalance (if applicable)
* Deployment via API (Flask / FastAPI)
* Integration with clinical decision support systems

---

#Tech Stack

* Python (Pandas, NumPy)
* Scikit-learn
* XGBoost
* SHAP
* Matplotlib / Seaborn



---
