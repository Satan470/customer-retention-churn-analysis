
import pandas as pd
import numpy as np
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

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

print("Customers loaded:", customers.shape)
print("Transactions loaded:", transactions.shape)



# ==========================================
# 2. BUILD SEPTEMBER CUSTOMER SNAPSHOT
# ==========================================

snapshot_date = pd.Timestamp("2025-09-30")

feature_start_date = pd.Timestamp("2024-01-01")
outcome_start_date = pd.Timestamp("2025-10-01")
outcome_end_date = pd.Timestamp("2025-12-29")


# Historical delivered transactions
historical_transactions = transactions[
    (transactions["order_status"] == "Delivered") &
    (transactions["order_date"] >= feature_start_date) &
    (transactions["order_date"] <= snapshot_date)
].copy()


# Future delivered transactions
future_transactions = transactions[
    (transactions["order_status"] == "Delivered") &
    (transactions["order_date"] >= outcome_start_date) &
    (transactions["order_date"] <= outcome_end_date)
].copy()


# Eligible customers
eligible_customers = customers[
    customers["signup_date"] <= snapshot_date
].copy()

historical_customer_ids = (
    historical_transactions["customer_id"].unique()
)

eligible_customers = eligible_customers[
    eligible_customers["customer_id"].isin(
        historical_customer_ids
    )
].copy()


# Create churn target
future_purchasers = (
    future_transactions["customer_id"].unique()
)

eligible_customers["churn"] = (
    ~eligible_customers["customer_id"].isin(
        future_purchasers
    )
).astype(int)


# ==========================================
# 3. CUSTOMER BEHAVIOUR FEATURES
# ==========================================

customer_features = (
    historical_transactions.groupby("customer_id")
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


# Recency
customer_features["recency_days"] = (
    snapshot_date - customer_features["last_purchase"]
).dt.days


# Add signup date
customer_features = customer_features.merge(
    eligible_customers[["customer_id", "signup_date"]],
    on="customer_id",
    how="left"
)


# Tenure
customer_features["tenure_days"] = (
    snapshot_date - customer_features["signup_date"]
).dt.days


# ==========================================
# 4. CREATE MODELING DATASET
# ==========================================

modeling_data = customer_features.merge(
    eligible_customers[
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


# Purchase frequency
modeling_data["purchase_frequency"] = (
    modeling_data["total_orders"] /
    (modeling_data["tenure_days"] / 365).clip(
        lower=1/365
    )
)


# Days between purchases
modeling_data["days_between_purchases"] = (
    (
        modeling_data["last_purchase"] -
        modeling_data["first_purchase"]
    ).dt.days /
    (modeling_data["total_orders"] - 1).clip(lower=1)
)


# Remove unnecessary columns
modeling_data = modeling_data.drop(
    columns=[
        "customer_id",
        "first_purchase",
        "last_purchase",
        "signup_date"
    ]
)


# ==========================================
# 5. VERIFY DATASET
# ==========================================

print("\n========== SEPTEMBER MODELING DATA ==========")

print("Shape:", modeling_data.shape)

print("\nMissing values:")
print(modeling_data.isnull().sum())

print("\nChurn distribution:")
print(modeling_data["churn"].value_counts())



# ==========================================
# 6. BUILD JUNE TRAINING DATA
# ==========================================

june_snapshot = pd.Timestamp("2025-06-30")

june_historical = transactions[
    (transactions["order_status"] == "Delivered") &
    (transactions["order_date"] >= pd.Timestamp("2024-01-01")) &
    (transactions["order_date"] <= june_snapshot)
].copy()

june_future = transactions[
    (transactions["order_status"] == "Delivered") &
    (transactions["order_date"] >= pd.Timestamp("2025-07-01")) &
    (transactions["order_date"] <= pd.Timestamp("2025-09-28"))
].copy()

june_eligible = customers[
    customers["signup_date"] <= june_snapshot
].copy()

june_eligible = june_eligible[
    june_eligible["customer_id"].isin(
        june_historical["customer_id"].unique()
    )
].copy()

june_future_purchasers = june_future["customer_id"].unique()

june_eligible["churn"] = (
    ~june_eligible["customer_id"].isin(
        june_future_purchasers
    )
).astype(int)


# ==========================================
# 7. CREATE JUNE FEATURES
# ==========================================

june_features = (
    june_historical.groupby("customer_id")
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

june_features["recency_days"] = (
    june_snapshot - june_features["last_purchase"]
).dt.days

june_features = june_features.merge(
    june_eligible[["customer_id", "signup_date"]],
    on="customer_id",
    how="left"
)

june_features["tenure_days"] = (
    june_snapshot - june_features["signup_date"]
).dt.days

june_modeling_data = june_features.merge(
    june_eligible[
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

june_modeling_data["city"] = (
    june_modeling_data["city"].fillna("Unknown")
)

june_modeling_data["purchase_frequency"] = (
    june_modeling_data["total_orders"] /
    (june_modeling_data["tenure_days"] / 365).clip(
        lower=1/365
    )
)

june_modeling_data["days_between_purchases"] = (
    (
        june_modeling_data["last_purchase"] -
        june_modeling_data["first_purchase"]
    ).dt.days /
    (june_modeling_data["total_orders"] - 1).clip(lower=1)
)

june_modeling_data = june_modeling_data.drop(
    columns=[
        "customer_id",
        "first_purchase",
        "last_purchase",
        "signup_date"
    ]
)


# ==========================================
# 8. TRAIN RANDOM FOREST
# ==========================================

X_june = june_modeling_data.drop(columns=["churn"])
y_june = june_modeling_data["churn"]

X_september = modeling_data.drop(columns=["churn"])

numeric_features = X_june.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_june.select_dtypes(
    include=["object", "str"]
).columns.tolist()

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

risk_model = Pipeline(steps=[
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

risk_model.fit(X_june, y_june)

print("\nJune model training completed!")


# ==========================================
# 9. PREDICT SEPTEMBER CHURN PROBABILITIES
# ==========================================

churn_probabilities = risk_model.predict_proba(
    X_september
)[:, 1]

print("\nFirst 10 churn probabilities:")
print(churn_probabilities[:10])

print("\nTotal predictions:", len(churn_probabilities))



# ==========================================
# 10. CREATE CUSTOMER RISK REPORT
# ==========================================

# Preserve September customer IDs in matching row order
september_customer_ids = customer_features["customer_id"].copy()

risk_report = pd.DataFrame({
    "customer_id": september_customer_ids.values,
    "churn_probability": churn_probabilities,
    "total_revenue": modeling_data["total_revenue"].values,
    "total_orders": modeling_data["total_orders"].values,
    "recency_days": modeling_data["recency_days"].values,
    "average_order_value": modeling_data["average_order_value"].values
})


# Assign risk categories
def assign_risk(probability):

    if probability >= 0.60:
        return "High Risk"

    elif probability >= 0.30:
        return "Medium Risk"

    else:
        return "Low Risk"


risk_report["risk_level"] = (
    risk_report["churn_probability"].apply(assign_risk)
)


# Calculate risk-weighted historical revenue
risk_report["risk_weighted_revenue"] = (
    risk_report["churn_probability"] *
    risk_report["total_revenue"]
)


# Sort customers by risk-weighted revenue
risk_report = risk_report.sort_values(
    "risk_weighted_revenue",
    ascending=False
)


# ==========================================
# 11. RISK SUMMARY
# ==========================================

print("\n========== CUSTOMER RISK SUMMARY ==========")

risk_summary = (
    risk_report.groupby("risk_level")
    .agg(
        customer_count=("customer_id", "count"),
        average_revenue=("total_revenue", "mean"),
        total_revenue=("total_revenue", "sum"),
        average_churn_probability=("churn_probability", "mean")
    )
    .reset_index()
)

print(risk_summary)


# ==========================================
# 12. TOP 15 RETENTION PRIORITY CUSTOMERS
# ==========================================

print("\n========== TOP 15 RETENTION PRIORITY CUSTOMERS ==========")

print(risk_report.head(15).round(2))


# ==========================================
# 13. SAVE REPORT
# ==========================================

os.makedirs("../reports", exist_ok=True)

risk_report.to_csv(
    "../reports/customer_churn_risk_predictions.csv",
    index=False
)

print("\nRisk report saved:",
      os.path.exists("../reports/customer_churn_risk_predictions.csv"))

