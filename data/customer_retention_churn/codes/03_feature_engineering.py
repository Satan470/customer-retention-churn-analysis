
import pandas as pd
import numpy as np
import os

# Load datasets
customers = pd.read_csv("../data/customers.csv")
transactions = pd.read_csv("../data/transactions.csv")

# Convert dates
customers["signup_date"] = pd.to_datetime(customers["signup_date"])
transactions["order_date"] = pd.to_datetime(transactions["order_date"])

# Define snapshot and observation periods
snapshot_date = pd.Timestamp("2025-09-30")
feature_start_date = pd.Timestamp("2024-01-01")

outcome_start_date = pd.Timestamp("2025-10-01")
outcome_end_date = pd.Timestamp("2025-12-29")

# Historical transactions: features only
historical_transactions = transactions[
    (transactions["order_status"] == "Delivered") &
    (transactions["order_date"] >= feature_start_date) &
    (transactions["order_date"] <= snapshot_date)
].copy()

# Future transactions: target only
future_transactions = transactions[
    (transactions["order_status"] == "Delivered") &
    (transactions["order_date"] >= outcome_start_date) &
    (transactions["order_date"] <= outcome_end_date)
].copy()

# Eligible customers
eligible_customers = customers[
    customers["signup_date"] <= snapshot_date
].copy()

historical_customer_ids = historical_transactions["customer_id"].unique()

eligible_customers = eligible_customers[
    eligible_customers["customer_id"].isin(historical_customer_ids)
].copy()

# Create churn target
future_purchasers = future_transactions["customer_id"].unique()

eligible_customers["churn"] = (
    ~eligible_customers["customer_id"].isin(future_purchasers)
).astype(int)

print("\n========== CHURN TARGET ==========")
print(eligible_customers["churn"].value_counts())
print("\nChurn rate:")
print(eligible_customers["churn"].mean() * 100)

# Build historical customer features
customer_features = (
    historical_transactions
    .groupby("customer_id")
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

# Recency and tenure
customer_features["recency_days"] = (
    snapshot_date - customer_features["last_purchase"]
).dt.days

customer_features = customer_features.merge(
    eligible_customers[["customer_id", "signup_date"]],
    on="customer_id",
    how="left"
)

customer_features["tenure_days"] = (
    snapshot_date - customer_features["signup_date"]
).dt.days

# Merge customer demographics and target

modeling_data = customer_features.merge(
    eligible_customers[
        ["customer_id", "age", "city", "region", "customer_segment", "churn"]
    ],
    on="customer_id",
    how="left"
)

# Handle missing demographic values
modeling_data["city"] = modeling_data["city"].fillna("Unknown")


# Additional features
modeling_data["purchase_frequency"] = (
    modeling_data["total_orders"] /
    (modeling_data["tenure_days"] / 365).clip(lower=1/365)
)

modeling_data["days_between_purchases"] = (
    (
        modeling_data["last_purchase"] -
        modeling_data["first_purchase"]
    ).dt.days /
    (modeling_data["total_orders"] - 1).clip(lower=1)
)

# Remove identifiers and raw dates
modeling_data = modeling_data.drop(
    columns=[
        "customer_id",
        "first_purchase",
        "last_purchase",
        "signup_date"
    ]
)

# Check output
print("\n========== MODELING DATA ==========")
print("Shape:", modeling_data.shape)

print("\nMissing values:")
print(modeling_data.isnull().sum())

print("\nFeature columns:")
print(modeling_data.columns.tolist())

# Save dataset
os.makedirs("../reports", exist_ok=True)

modeling_data.to_csv(
    "../reports/churn_modeling_dataset.csv",
    index=False
)

print("\nModeling dataset saved:",
      os.path.exists("../reports/churn_modeling_dataset.csv"))
