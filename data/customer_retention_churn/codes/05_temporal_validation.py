
import pandas as pd
import numpy as np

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

# ==========================================
# 1. LOAD DATA
# ==========================================

customers = pd.read_csv("../data/customers.csv")
transactions = pd.read_csv("../data/transactions.csv")

customers["signup_date"] = pd.to_datetime(
    customers["signup_date"]
)

transactions["order_date"] = pd.to_datetime(
    transactions["order_date"]
)

print("Customers:", customers.shape)
print("Transactions:", transactions.shape)


# ==========================================
# 2. CREATE SNAPSHOT FUNCTION
# ==========================================

def build_snapshot(snapshot_date):

    feature_start_date = pd.Timestamp("2024-01-01")

    outcome_start_date = snapshot_date + pd.Timedelta(days=1)
    outcome_end_date = snapshot_date + pd.Timedelta(days=90)

    # Historical transactions
    historical = transactions[
        (transactions["order_status"] == "Delivered") &
        (transactions["order_date"] >= feature_start_date) &
        (transactions["order_date"] <= snapshot_date)
    ].copy()

    # Future transactions: used only for target
    future = transactions[
        (transactions["order_status"] == "Delivered") &
        (transactions["order_date"] >= outcome_start_date) &
        (transactions["order_date"] <= outcome_end_date)
    ].copy()

    # Eligible customers
    eligible = customers[
        customers["signup_date"] <= snapshot_date
    ].copy()

    historical_ids = historical["customer_id"].unique()

    eligible = eligible[
        eligible["customer_id"].isin(historical_ids)
    ].copy()

    # Create churn target
    future_purchasers = future["customer_id"].unique()

    eligible["churn"] = (
        ~eligible["customer_id"].isin(future_purchasers)
    ).astype(int)

    # Historical customer behaviour
    features = (
        historical.groupby("customer_id")
        .agg(
            total_orders=("transaction_id", "count"),
            total_revenue=("net_revenue", "sum"),
            total_quantity=("quantity", "sum"),
            average_order_value=("net_revenue", "mean"),
            first_purchase=("order_date", "min"),
            last_purchase=("order_date", "max"),
            average_discount=("discount_pct", "mean")
        )
        .reset_index()
    )

    features["recency_days"] = (
        snapshot_date - features["last_purchase"]
    ).dt.days

    features = features.merge(
        eligible[["customer_id", "signup_date"]],
        on="customer_id",
        how="left"
    )

    features["tenure_days"] = (
        snapshot_date - features["signup_date"]
    ).dt.days

    modeling_data = features.merge(
        eligible[
            [
                "customer_id",
                "age",
                "city",
                "region",
                "customer_segment",
                "churn"
            ]
        ],
        on="customer_id",
        how="left"
    )

    modeling_data["city"] = (
        modeling_data["city"].fillna("Unknown")
    )

    modeling_data["purchase_frequency"] = (
        modeling_data["total_orders"] /
        (modeling_data["tenure_days"] / 365).clip(
            lower=1/365
        )
    )

    modeling_data["days_between_purchases"] = (
        (modeling_data["last_purchase"] -
         modeling_data["first_purchase"]).dt.days /
        (modeling_data["total_orders"] - 1).clip(lower=1)
    )

    modeling_data = modeling_data.drop(
        columns=[
            "customer_id",
            "first_purchase",
            "last_purchase",
            "signup_date"
        ]
    )

    return modeling_data


# ==========================================
# 3. BUILD JUNE AND SEPTEMBER SNAPSHOTS
# ==========================================

june_data = build_snapshot(
    pd.Timestamp("2025-06-30")
)

september_data = build_snapshot(
    pd.Timestamp("2025-09-30")
)


# ==========================================
# 4. CHECK SNAPSHOT RESULTS
# ==========================================

print("\n========== JUNE SNAPSHOT ==========")

print("Shape:", june_data.shape)
print("\nChurn distribution:")
print(june_data["churn"].value_counts())

print("\nChurn percentage:")
print(june_data["churn"].mean() * 100)


print("\n========== SEPTEMBER SNAPSHOT ==========")

print("Shape:", september_data.shape)
print("\nChurn distribution:")
print(september_data["churn"].value_counts())

print("\nChurn percentage:")
print(september_data["churn"].mean() * 100)



from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# ==========================================
# 5. SPLIT JUNE FEATURES AND TARGET
# ==========================================

X_june = june_data.drop(columns=["churn"])
y_june = june_data["churn"]

X_september = september_data.drop(columns=["churn"])
y_september = september_data["churn"]


# ==========================================
# 6. IDENTIFY FEATURE TYPES
# ==========================================

numeric_features = X_june.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_june.select_dtypes(
    include=["object", "str"]
).columns.tolist()

print("\nNumeric features:", numeric_features)
print("\nCategorical features:", categorical_features)


# ==========================================
# 7. CREATE PREPROCESSING PIPELINE
# ==========================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# ==========================================
# 8. CREATE RANDOM FOREST MODEL
# ==========================================

temporal_model = Pipeline(steps=[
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


# ==========================================
# 9. TRAIN ON JUNE DATA
# ==========================================

temporal_model.fit(X_june, y_june)

print("\nJune training completed successfully!")


# ==========================================
# 10. PREDICT SEPTEMBER CHURN
# ==========================================

y_pred_temporal = temporal_model.predict(X_september)

y_prob_temporal = (
    temporal_model.predict_proba(X_september)[:, 1]
)


# ==========================================
# 11. EVALUATE TEMPORAL MODEL
# ==========================================

print("\n========== TEMPORAL MODEL RESULTS ==========")

print("Accuracy:",
      round(accuracy_score(y_september, y_pred_temporal), 4))

print("Precision:",
      round(precision_score(y_september, y_pred_temporal), 4))

print("Recall:",
      round(recall_score(y_september, y_pred_temporal), 4))

print("F1 Score:",
      round(f1_score(y_september, y_pred_temporal), 4))

print("ROC-AUC:",
      round(roc_auc_score(y_september, y_prob_temporal), 4))


print("\nConfusion Matrix:")
print(confusion_matrix(y_september, y_pred_temporal))


print("\nClassification Report:")
print(classification_report(
    y_september,
    y_pred_temporal
))



# ==========================================
# 12. TEMPORAL THRESHOLD COMPARISON
# ==========================================

thresholds = [0.30, 0.40, 0.50, 0.60]

print("\n========== TEMPORAL THRESHOLD COMPARISON ==========")

for threshold in thresholds:

    y_pred_threshold = (
        y_prob_temporal >= threshold
    ).astype(int)

    precision = precision_score(
        y_september,
        y_pred_threshold,
        zero_division=0
    )

    recall = recall_score(
        y_september,
        y_pred_threshold,
        zero_division=0
    )

    f1 = f1_score(
        y_september,
        y_pred_threshold,
        zero_division=0
    )

    print(f"\nThreshold: {threshold}")

    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("Confusion Matrix:")
    print(confusion_matrix(
        y_september,
        y_pred_threshold
    ))



# ==========================================
# 13. SAVE THRESHOLD COMPARISON REPORT
# ==========================================

import os

threshold_results = []

for threshold in thresholds:

    y_pred_threshold = (
        y_prob_temporal >= threshold
    ).astype(int)

    threshold_results.append({
        "threshold": threshold,
        "precision": precision_score(
            y_september, y_pred_threshold,
            zero_division=0
        ),
        "recall": recall_score(
            y_september, y_pred_threshold,
            zero_division=0
        ),
        "f1_score": f1_score(
            y_september, y_pred_threshold,
            zero_division=0
        )
    })

threshold_df = pd.DataFrame(threshold_results)

print("\n========== SAVED THRESHOLD RESULTS ==========")
print(threshold_df.to_string(index=False))

os.makedirs("../reports", exist_ok=True)

threshold_df.to_csv(
    "../reports/temporal_threshold_comparison.csv",
    index=False
)

print(
    "\nThreshold report saved:",
    os.path.exists("../reports/temporal_threshold_comparison.csv")
)
