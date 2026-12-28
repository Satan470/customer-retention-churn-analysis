import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Load modeling dataset
df = pd.read_csv("../reports/churn_modeling_dataset.csv")

print("DATASET SHAPE:", df.shape)

print("\nFIRST FIVE ROWS:")
print(df.head())

print("\nTARGET DISTRIBUTION:")
print(df["churn"].value_counts())



# Separate features and target

X = df.drop(columns=["churn"])
y = df["churn"]

print("\nFEATURE SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)

# Identify numerical and categorical columns

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

print("\nNUMERICAL FEATURES:")
print(numeric_features)

print("\nCATEGORICAL FEATURES:")
print(categorical_features)


# Train-test split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN TEST SPLIT ==========")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())



# Numerical preprocessing

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("\nPreprocessing pipeline created successfully.")



# Build Logistic Regression pipeline

logistic_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# Train model

logistic_model.fit(X_train, y_train)

print("\n========== LOGISTIC REGRESSION ==========")
print("Model training completed successfully!")

# Predictions

y_pred_lr = logistic_model.predict(X_test)

y_prob_lr = logistic_model.predict_proba(X_test)[:, 1]

print("\nFirst 10 predictions:")
print(y_pred_lr[:10])

print("\nFirst 10 churn probabilities:")
print(y_prob_lr[:10])



# Logistic Regression Evaluation

accuracy_lr = accuracy_score(y_test, y_pred_lr)
precision_lr = precision_score(y_test, y_pred_lr)
recall_lr = recall_score(y_test, y_pred_lr)
f1_lr = f1_score(y_test, y_pred_lr)
roc_auc_lr = roc_auc_score(y_test, y_prob_lr)

cm_lr = confusion_matrix(y_test, y_pred_lr)

print("\n========== LOGISTIC REGRESSION RESULTS ==========")

print("Accuracy:", round(accuracy_lr, 4))
print("Precision:", round(precision_lr, 4))
print("Recall:", round(recall_lr, 4))
print("F1 Score:", round(f1_lr, 4))
print("ROC-AUC:", round(roc_auc_lr, 4))

print("\nConfusion Matrix:")
print(cm_lr)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr))



# Build Random Forest pipeline

random_forest_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# Train model

random_forest_model.fit(X_train, y_train)

print("\n========== RANDOM FOREST ==========")
print("Model training completed successfully!")

# Predictions

y_pred_rf = random_forest_model.predict(X_test)

y_prob_rf = random_forest_model.predict_proba(X_test)[:, 1]

print("\nFirst 10 predictions:")
print(y_pred_rf[:10])

print("\nFirst 10 churn probabilities:")
print(y_prob_rf[:10])



# Random Forest Evaluation

accuracy_rf = accuracy_score(y_test, y_pred_rf)
precision_rf = precision_score(y_test, y_pred_rf)
recall_rf = recall_score(y_test, y_pred_rf)
f1_rf = f1_score(y_test, y_pred_rf)
roc_auc_rf = roc_auc_score(y_test, y_prob_rf)

cm_rf = confusion_matrix(y_test, y_pred_rf)

print("\n========== RANDOM FOREST RESULTS ==========")

print("Accuracy:", round(accuracy_rf, 4))
print("Precision:", round(precision_rf, 4))
print("Recall:", round(recall_rf, 4))
print("F1 Score:", round(f1_rf, 4))
print("ROC-AUC:", round(roc_auc_rf, 4))

print("\nConfusion Matrix:")
print(cm_rf)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))



# Random Forest Feature Importance

feature_names = (
    random_forest_model
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

importance_values = (
    random_forest_model
    .named_steps["classifier"]
    .feature_importances_
)

feature_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": importance_values
})

feature_importance = feature_importance.sort_values(
    by="importance",
    ascending=False
)

print("\n========== TOP 15 CHURN FACTORS ==========")
print(feature_importance.head(15).to_string(index=False))

# Save feature importance report

os.makedirs("../reports", exist_ok=True)

feature_importance.to_csv(
    "../reports/churn_feature_importance.csv",
    index=False
)

print("\nFeature importance saved:",
      os.path.exists("../reports/churn_feature_importance.csv"))



# Top 15 Feature Importance Visualization

top_features = feature_importance.head(15).sort_values(
    by="importance",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["feature"].str.replace("num__", "").str.replace("cat__", ""),
    top_features["importance"]
)

plt.title("Top 15 Customer Churn Prediction Factors")
plt.xlabel("Feature Importance")
plt.ylabel("Features")

plt.tight_layout()

os.makedirs("../visualizations", exist_ok=True)

plt.savefig(
    "../visualizations/churn_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nFeature importance chart saved successfully!")



# ==========================================
# SAVE MODEL COMPARISON REPORT
# ==========================================

model_comparison = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Accuracy": [accuracy_lr, accuracy_rf],
    "Precision": [precision_lr, precision_rf],
    "Recall": [recall_lr, recall_rf],
    "F1 Score": [f1_lr, f1_rf],
    "ROC-AUC": [roc_auc_lr, roc_auc_rf]
})

print("\n========== MODEL COMPARISON ==========")
print(model_comparison.to_string(index=False))

# Save report
model_comparison.to_csv(
    "../reports/model_comparison.csv",
    index=False
)

print("\nModel comparison report saved:",
      os.path.exists("../reports/model_comparison.csv"))
