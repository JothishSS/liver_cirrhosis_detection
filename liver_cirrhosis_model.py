
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

# Load Dataset
df = pd.read_csv("liver_cirrhosis.csv")

# Remove duplicates
df = df.drop_duplicates()

# Remove leakage columns
df = df.drop(["N_Days", "Status"], axis=1)

# Encode categorical features
cat_cols = df.select_dtypes(include='object').columns

le_dict = {}

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# Encode target variable
target_encoder = LabelEncoder()
y = target_encoder.fit_transform(df["Stage"])

# Features and target
X = df.drop("Stage", axis=1)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scaling for Logistic Regression
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Logistic Regression
lr = LogisticRegression(max_iter=1000)

lr.fit(X_train_scaled, y_train)

y_pred_lr = lr.predict(X_test_scaled)

# Random Forest
rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

# XGBoost
xgb = XGBClassifier(
    eval_metric='mlogloss',
    random_state=42
)

xgb.fit(X_train, y_train)

y_pred_xgb = xgb.predict(X_test)

# Evaluation Function
def evaluate_model(y_true, y_pred, model_name):

    print(f"\n--- {model_name} ---")

    print("Accuracy:", accuracy_score(y_true, y_pred))

    print(classification_report(y_true, y_pred))

# Evaluate Models
evaluate_model(y_test, y_pred_lr, "Logistic Regression")
evaluate_model(y_test, y_pred_rf, "Random Forest")
evaluate_model(y_test, y_pred_xgb, "XGBoost")

# Cross Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(xgb, X, y, cv=cv)

print("\nCross Validation Scores:", scores)
print("Mean CV Accuracy:", scores.mean())

# Confusion Matrix
plt.figure(figsize=(6,5))

sns.heatmap(
    confusion_matrix(y_test, y_pred_xgb),
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("XGBoost Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("confusion_matrix.png")
plt.close()

# Feature Importance
feature_importance = pd.Series(
    xgb.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(10,6))

feature_importance.plot(kind='bar')

plt.title("Feature Importance")

plt.tight_layout()

plt.savefig("feature_importance.png")
plt.close()

# SHAP Explainability
explainer = shap.TreeExplainer(xgb)

shap_values = explainer.shap_values(X_test)

# SHAP Bar Plot
shap.summary_plot(
    shap_values,
    X_test,
    plot_type="bar",
    show=False
)

plt.savefig("shap_bar_plot.png", bbox_inches='tight')
plt.close()

# SHAP Beeswarm Plot
shap.summary_plot(
    shap_values,
    X_test,
    show=False
)

plt.savefig("shap_beeswarm_plot.png", bbox_inches='tight')
plt.close()

# Save model
joblib.dump(xgb, "liver_cirrhosis_xgboost.pkl")

print("\nProject execution completed successfully.")
