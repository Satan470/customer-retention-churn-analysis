import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

os.makedirs("../visualizations", exist_ok=True)


# Load datasets
customers = pd.read_csv("../data/customers.csv")
products = pd.read_csv("../data/products.csv")
transactions = pd.read_csv("../data/transactions.csv")
marketing = pd.read_csv("../data/marketing.csv")

# Display dataset dimensions
print("CUSTOMERS SHAPE:", customers.shape)
print("PRODUCTS SHAPE:", products.shape)
print("TRANSACTIONS SHAPE:", transactions.shape)
print("MARKETING SHAPE:", marketing.shape)



# Inspect column names and data types

print("\n========== CUSTOMERS INFO ==========")
print(customers.info())

print("\n========== PRODUCTS INFO ==========")
print(products.info())

print("\n========== TRANSACTIONS INFO ==========")
print(transactions.info())

print("\n========== MARKETING INFO ==========")
print(marketing.info())



# Missing value analysis

datasets = {
    "Customers": customers,
    "Products": products,
    "Transactions": transactions,
    "Marketing": marketing
}

for name, data in datasets.items():
    print(f"\n========== {name.upper()} MISSING VALUES ==========")

    missing = data.isnull().sum()

    missing_summary = pd.DataFrame({
        "Missing Values": missing,
        "Missing Percentage": (missing / len(data)) * 100
    })

    print(missing_summary[missing_summary["Missing Values"] > 0])



# Handle missing values

customers["city"] = customers["city"].fillna("Unknown")

marketing["campaign_channel"] = (
    marketing["campaign_channel"].fillna("Unknown")
)

# Verify missing values are handled

print("\nCUSTOMERS MISSING VALUES AFTER CLEANING:")
print(customers.isnull().sum())

print("\nMARKETING MISSING VALUES AFTER CLEANING:")
print(marketing.isnull().sum())



# Duplicate analysis

print("\n========== DUPLICATE ROW ANALYSIS ==========")

print("Customers duplicate rows:", customers.duplicated().sum())
print("Products duplicate rows:", products.duplicated().sum())
print("Transactions duplicate rows:", transactions.duplicated().sum())
print("Marketing duplicate rows:", marketing.duplicated().sum())


print("\n========== DUPLICATE ID ANALYSIS ==========")

print("Duplicate Customer IDs:", customers["customer_id"].duplicated().sum())
print("Duplicate Product IDs:", products["product_id"].duplicated().sum())
print("Duplicate Transaction IDs:", transactions["transaction_id"].duplicated().sum())
print("Duplicate Campaign IDs:", marketing["campaign_id"].duplicated().sum())



# Referential integrity checks

print("\n========== DATASET RELATIONSHIP VALIDATION ==========")

invalid_transaction_customers = (
    ~transactions["customer_id"].isin(customers["customer_id"])
).sum()

invalid_transaction_products = (
    ~transactions["product_id"].isin(products["product_id"])
).sum()

invalid_marketing_customers = (
    ~marketing["customer_id"].isin(customers["customer_id"])
).sum()

print("Invalid transaction customer IDs:", invalid_transaction_customers)
print("Invalid transaction product IDs:", invalid_transaction_products)
print("Invalid marketing customer IDs:", invalid_marketing_customers)



# Convert date columns

customers["signup_date"] = pd.to_datetime(customers["signup_date"])
transactions["order_date"] = pd.to_datetime(transactions["order_date"])
marketing["campaign_date"] = pd.to_datetime(marketing["campaign_date"])

print("\n========== DATE DATA TYPES ==========")

print("Customer signup date:", customers["signup_date"].dtype)
print("Transaction order date:", transactions["order_date"].dtype)
print("Marketing campaign date:", marketing["campaign_date"].dtype)



# Date range analysis

print("\n========== DATE RANGE ANALYSIS ==========")

print("Customer signup dates:")
print("Earliest:", customers["signup_date"].min())
print("Latest:", customers["signup_date"].max())

print("\nTransaction dates:")
print("Earliest:", transactions["order_date"].min())
print("Latest:", transactions["order_date"].max())

print("\nMarketing campaign dates:")
print("Earliest:", marketing["campaign_date"].min())
print("Latest:", marketing["campaign_date"].max())


# Check invalid dates
print("\n========== INVALID DATE CHECK ==========")

print("Invalid customer signup dates:",
      customers["signup_date"].isna().sum())

print("Invalid transaction dates:",
      transactions["order_date"].isna().sum())

print("Invalid marketing dates:",
      marketing["campaign_date"].isna().sum())



# Transaction status analysis

print("\n========== TRANSACTION STATUS ANALYSIS ==========")

status_counts = transactions["order_status"].value_counts()

print(status_counts)

print("\nStatus percentages:")
print(
    (transactions["order_status"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\n========== UNIQUE CATEGORIES ==========")

print("Order statuses:", transactions["order_status"].unique())
print("Customer segments:", customers["customer_segment"].unique())
print("Product categories:", products["category"].unique())
print("Marketing channels:", marketing["campaign_channel"].unique())



# Filter delivered transactions

delivered_transactions = transactions[
    transactions["order_status"] == "Delivered"
].copy()

print("\n========== DELIVERED TRANSACTIONS ==========")

print("Total delivered transactions:", len(delivered_transactions))

print("Unique purchasing customers:",
      delivered_transactions["customer_id"].nunique())

print("Total delivered revenue:",
      delivered_transactions["net_revenue"].sum())

print("\nDelivered transactions sample:")
print(delivered_transactions.head())



# Customer purchasing metrics

customer_metrics = (
    delivered_transactions
    .groupby("customer_id")
    .agg(
        total_orders=("transaction_id", "count"),
        total_revenue=("net_revenue", "sum"),
        last_purchase=("order_date", "max"),
        first_purchase=("order_date", "min")
    )
    .reset_index()
)

# Calculate average order value
customer_metrics["AOV"] = (
    customer_metrics["total_revenue"] /
    customer_metrics["total_orders"]
)

print("\n========== CUSTOMER PURCHASING METRICS ==========")

print(customer_metrics.head(10))

print("\nTotal customers with purchases:",
      customer_metrics["customer_id"].nunique())

print("\nAverage customer revenue:",
      customer_metrics["total_revenue"].mean())

print("\nAverage orders per customer:",
      customer_metrics["total_orders"].mean())



# Calculate customer recency

analysis_date = pd.Timestamp("2025-12-31")

customer_metrics["recency_days"] = (
    analysis_date - customer_metrics["last_purchase"]
).dt.days

print("\n========== CUSTOMER RECENCY ANALYSIS ==========")

print(customer_metrics[
    ["customer_id", "last_purchase", "recency_days"]
].head(10))

print("\nRecency statistics:")
print(customer_metrics["recency_days"].describe())

print("\nCustomers by recency group:")

customer_metrics["recency_group"] = pd.cut(
    customer_metrics["recency_days"],
    bins=[-1, 30, 60, 90, 180, float("inf")],
    labels=["0-30 days", "31-60 days", "61-90 days",
            "91-180 days", "180+ days"]
)

print(customer_metrics["recency_group"].value_counts().sort_index())



# RFM scoring

customer_metrics["R_score"] = pd.qcut(
    customer_metrics["recency_days"].rank(method="first"),
    5,
    labels=[5, 4, 3, 2, 1]
).astype(int)

customer_metrics["F_score"] = pd.qcut(
    customer_metrics["total_orders"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)

customer_metrics["M_score"] = pd.qcut(
    customer_metrics["total_revenue"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)

# Combined RFM score
customer_metrics["RFM_score"] = (
    customer_metrics["R_score"] +
    customer_metrics["F_score"] +
    customer_metrics["M_score"]
)

print("\n========== RFM ANALYSIS ==========")

print(customer_metrics[
    ["customer_id", "R_score", "F_score",
     "M_score", "RFM_score"]
].head(15))

print("\nRFM score distribution:")
print(customer_metrics["RFM_score"].value_counts().sort_index())



# CUSTOMER SEGMENTATION

def assign_segment(score):

    if score >= 13:
        return "Champions"

    elif score >= 10:
        return "Loyal Customers"

    elif score >= 7:
        return "Potential Loyalists"

    elif score >= 5:
        return "At Risk"

    else:
        return "Hibernating"


customer_metrics["customer_segment_rfm"] = (
    customer_metrics["RFM_score"].apply(assign_segment)
)

print("\n========== CUSTOMER SEGMENTATION ==========")

segment_analysis = (
    customer_metrics
    .groupby("customer_segment_rfm")
    .agg(
        total_customers=("customer_id", "count"),
        average_revenue=("total_revenue", "mean"),
        total_revenue=("total_revenue", "sum"),
        average_orders=("total_orders", "mean")
    )
    .reset_index()
)

print(segment_analysis)

print("\nCustomer percentage by segment:")

print(
    customer_metrics["customer_segment_rfm"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)



plt.figure(figsize=(10, 6))

sns.barplot(
    data=segment_analysis,
    x="customer_segment_rfm",
    y="total_revenue"
)

plt.title("Total Revenue by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Total Revenue")

plt.xticks(rotation=25)
plt.ticklabel_format(style="plain", axis="y")

plt.tight_layout()

plt.savefig(
    "../visualizations/revenue_by_customer_segment.png",
    dpi=300
)

plt.show()



import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 6))

sns.barplot(
    data=segment_analysis,
    x="customer_segment_rfm",
    y="total_customers"
)

plt.title("Customer Distribution by RFM Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")
plt.xticks(rotation=25)

plt.tight_layout()

plt.savefig(
    "../visualizations/customer_segment_distribution.png",
    dpi=300
)

plt.show()



import os

chart_path = "../visualizations/revenue_by_customer_segment.png"

print("\nChart saved:", os.path.exists(chart_path))
print("Full path:", os.path.abspath(chart_path))



# CHURN ANALYSIS TIMELINE

snapshot_date = pd.Timestamp("2025-09-30")

feature_start_date = pd.Timestamp("2024-01-01")

outcome_start_date = pd.Timestamp("2025-10-01")

outcome_end_date = pd.Timestamp("2025-12-29")

print("\n========== CHURN ANALYSIS TIMELINE ==========")

print("Feature period:", feature_start_date.date(), "to", snapshot_date.date())

print("Snapshot date:", snapshot_date.date())

print("Outcome period:", outcome_start_date.date(), "to", outcome_end_date.date())

print(
    "Outcome window days:",
    (outcome_end_date - outcome_start_date).days + 1
)



# HISTORICAL DELIVERED TRANSACTIONS

historical_transactions = transactions[
    (transactions["order_status"] == "Delivered") &
    (transactions["order_date"] >= feature_start_date) &
    (transactions["order_date"] <= snapshot_date)
].copy()

print("\n========== HISTORICAL TRANSACTIONS ==========")

print("Historical transactions:", len(historical_transactions))

print(
    "Unique historical customers:",
    historical_transactions["customer_id"].nunique()
)

print(
    "Historical revenue:",
    round(historical_transactions["net_revenue"].sum(), 2)
)



# FUTURE DELIVERED TRANSACTIONS

future_transactions = transactions[
    (transactions["order_status"] == "Delivered") &
    (transactions["order_date"] >= outcome_start_date) &
    (transactions["order_date"] <= outcome_end_date)
].copy()

print("\n========== FUTURE TRANSACTIONS ==========")

print("Future transactions:", len(future_transactions))

print(
    "Unique future purchasing customers:",
    future_transactions["customer_id"].nunique()
)

print(
    "Future revenue:",
    round(future_transactions["net_revenue"].sum(), 2)
)



# ELIGIBLE CUSTOMERS

eligible_customers = customers[
    customers["signup_date"] <= snapshot_date
].copy()

historical_customer_ids = historical_transactions[
    "customer_id"
].unique()

eligible_customers = eligible_customers[
    eligible_customers["customer_id"].isin(historical_customer_ids)
].copy()

print("\n========== ELIGIBLE CUSTOMERS ==========")

print("Eligible customers:", len(eligible_customers))

print(
    "Unique eligible IDs:",
    eligible_customers["customer_id"].nunique()
)

print(eligible_customers.head())



# STEP 19: CREATE CHURN TARGET

future_purchasers = future_transactions["customer_id"].unique()

eligible_customers["churn"] = (
    ~eligible_customers["customer_id"].isin(future_purchasers)
).astype(int)

print("\n========== CHURN TARGET DISTRIBUTION ==========")

print(
    eligible_customers["churn"]
    .value_counts()
    .sort_index()
)

print("\nChurn percentage:")

print(
    (eligible_customers["churn"].value_counts(normalize=True) * 100)
    .sort_index()
    .round(2)
)

print("\nChurn interpretation:")
print("0 = Customer purchased during the outcome period")
print("1 = Customer did not purchase during the outcome period")



# STEP 20: HISTORICAL CUSTOMER FEATURES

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

# Recency as of snapshot date
customer_features["recency_days"] = (
    snapshot_date - customer_features["last_purchase"]
).dt.days

# Customer tenure as of snapshot date
customer_features = customer_features.merge(
    eligible_customers[["customer_id", "signup_date"]],
    on="customer_id",
    how="left"
)

customer_features["tenure_days"] = (
    snapshot_date - customer_features["signup_date"]
).dt.days

print("\n========== HISTORICAL CUSTOMER FEATURES ==========")
print(customer_features.head(10))

print("\nFeature dataset shape:")
print(customer_features.shape)

print("\nMissing values:")
print(customer_features.isnull().sum())



# STEP 21: CREATE FINAL CUSTOMER DATASET

# Add customer demographics and churn target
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

print("\n========== FINAL MODELING DATASET ==========")

print(modeling_data.head(10))

print("\nDataset shape:")
print(modeling_data.shape)

print("\nColumn names:")
print(modeling_data.columns.tolist())

print("\nMissing values:")
print(modeling_data.isnull().sum())

print("\nChurn distribution:")
print(modeling_data["churn"].value_counts())



# STEP 22: FEATURE ENGINEERING AND DATA LEAKAGE CHECK

modeling_data["purchase_frequency"] = (
    modeling_data["total_orders"] /
    (modeling_data["tenure_days"] / 365).clip(lower=1/365)
)

modeling_data["days_between_purchases"] = (
    (modeling_data["last_purchase"] -
     modeling_data["first_purchase"]).dt.days /
    (modeling_data["total_orders"] - 1).clip(lower=1)
)

# Remove raw date columns and customer identifier
modeling_data = modeling_data.drop(
    columns=[
        "customer_id",
        "first_purchase",
        "last_purchase",
        "signup_date"
    ]
)

print("\n========== PREPARED MODELING DATA ==========")
print(modeling_data.head())

print("\nDataset shape:")
print(modeling_data.shape)

print("\nData types:")
print(modeling_data.dtypes)

print("\nMissing values:")
print(modeling_data.isnull().sum())

print("\nTarget distribution:")
print(modeling_data["churn"].value_counts())



# STEP 23: ENCODE CATEGORICAL VARIABLES

modeling_data_encoded = pd.get_dummies(
    modeling_data,
    columns=["city", "region", "customer_segment"],
    drop_first=True,
    dtype=int
)

print("\n========== ENCODED MODELING DATA ==========")

print(modeling_data_encoded.head())

print("\nEncoded dataset shape:")
print(modeling_data_encoded.shape)

print("\nData types:")
print(modeling_data_encoded.dtypes)

print("\nMissing values:")
print(modeling_data_encoded.isnull().sum().sum())

print("\nTarget distribution:")
print(modeling_data_encoded["churn"].value_counts())



# STEP 24: TRAIN-TEST SPLIT

from sklearn.model_selection import train_test_split

# Separate input features and target
X = modeling_data_encoded.drop(columns=["churn"])
y = modeling_data_encoded["churn"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN-TEST SPLIT ==========")

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True).mul(100).round(2))

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True).mul(100).round(2))



# STEP 25: LOGISTIC REGRESSION MODEL

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Create model pipeline
logistic_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=2000))
])

# Train model
logistic_model.fit(X_train, y_train)

# Predict test data
y_pred = logistic_model.predict(X_test)

# Prediction probabilities
y_probability = logistic_model.predict_proba(X_test)[:, 1]

print("\n========== LOGISTIC REGRESSION ==========")

print("Model trained successfully!")

print("\nFirst 10 actual values:")
print(y_test.head(10).values)

print("\nFirst 10 predicted values:")
print(y_pred[:10])

print("\nFirst 10 churn probabilities:")
print(y_probability[:10].round(3))



# STEP 26: MODEL EVALUATION

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

roc_auc = roc_auc_score(y_test, y_probability)

print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))

print("\n========== CONFUSION MATRIX ==========")

cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Retained", "Churned"]
    )
)



from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

thresholds = [0.50, 0.40, 0.30]

print("\n========== THRESHOLD COMPARISON ==========")

for threshold in thresholds:

    custom_predictions = (
        y_probability >= threshold
    ).astype(int)

    print(f"\nTHRESHOLD: {threshold}")

    print(
        "Precision:",
        round(precision_score(y_test, custom_predictions), 4)
    )

    print(
        "Recall:",
        round(recall_score(y_test, custom_predictions), 4)
    )

    print(
        "F1 Score:",
        round(f1_score(y_test, custom_predictions), 4)
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, custom_predictions))



from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)



# Separate features and target

X = modeling_data.drop(columns=["churn"])
y = modeling_data["churn"]

# Identify column types

numeric_features = [
    "total_orders",
    "total_revenue",
    "total_quantity",
    "average_order_value",
    "average_discount",
    "recency_days",
    "tenure_days",
    "age",
    "purchase_frequency",
    "days_between_purchases"
]

categorical_features = [
    "city",
    "region",
    "customer_segment"
]

# Split the data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)



preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            ),
            categorical_features
        )
    ]
)



improved_logistic_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(max_iter=2000)
        )
    ]
)

# Train the model
improved_logistic_model.fit(X_train, y_train)

# Predictions
improved_y_pred = improved_logistic_model.predict(X_test)

# Churn probabilities
improved_y_probability = (
    improved_logistic_model.predict_proba(X_test)[:, 1]
)

print("Improved Logistic Regression trained successfully!")
print("Predictions:", improved_y_pred[:10])
print("Churn probabilities:", improved_y_probability[:10].round(3))



print("\n========== IMPROVED MODEL PERFORMANCE ==========")

print("Accuracy:", round(
    accuracy_score(y_test, improved_y_pred), 4
))

print("Precision:", round(
    precision_score(y_test, improved_y_pred), 4
))

print("Recall:", round(
    recall_score(y_test, improved_y_pred), 4
))

print("F1 Score:", round(
    f1_score(y_test, improved_y_pred), 4
))

print("ROC-AUC:", round(
    roc_auc_score(y_test, improved_y_probability), 4
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, improved_y_pred))



from sklearn.ensemble import RandomForestClassifier



random_forest_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_split=10,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

# Train
random_forest_model.fit(X_train, y_train)

# Predictions
rf_y_pred = random_forest_model.predict(X_test)

# Probabilities
rf_y_probability = (
    random_forest_model.predict_proba(X_test)[:, 1]
)

print("Random Forest trained successfully!")



print("\n========== RANDOM FOREST PERFORMANCE ==========")

print("Accuracy:", round(
    accuracy_score(y_test, rf_y_pred), 4
))

print("Precision:", round(
    precision_score(y_test, rf_y_pred), 4
))

print("Recall:", round(
    recall_score(y_test, rf_y_pred), 4
))

print("F1 Score:", round(
    f1_score(y_test, rf_y_pred), 4
))

print("ROC-AUC:", round(
    roc_auc_score(y_test, rf_y_probability), 4
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_y_pred))



# Get transformed feature names

feature_names = (
    random_forest_model
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

# Get feature importance

feature_importance = (
    random_forest_model
    .named_steps["classifier"]
    .feature_importances_
)

# Create DataFrame

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": feature_importance
})

# Sort from highest to lowest

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\n========== TOP 15 CHURN FACTORS ==========")

print(importance_df.head(15).to_string(index=False))



top_features = importance_df.head(15).sort_values(
    by="importance",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["feature"],
    top_features["importance"]
)

plt.title("Top 15 Factors Influencing Churn Predictions")
plt.xlabel("Feature Importance")
plt.ylabel("Customer Features")
plt.tight_layout()

plt.savefig(
    "../visualizations/top_15_churn_factors.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Chart saved successfully!")



from sklearn.inspection import permutation_importance

# Calculate permutation importance
permutation_result = permutation_importance(
    random_forest_model,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="f1",
    n_jobs=-1
)

# Create importance DataFrame
permutation_df = pd.DataFrame({
    "feature": X_test.columns,
    "importance_mean": permutation_result.importances_mean,
    "importance_std": permutation_result.importances_std
})

# Sort by importance
permutation_df = permutation_df.sort_values(
    by="importance_mean",
    ascending=False
)

print("\n========== PERMUTATION FEATURE IMPORTANCE ==========")
print(permutation_df.head(15).to_string(index=False))



# ==========================================
# STEP 33: FEATURE SELECTION EXPERIMENT
# ==========================================

selected_features = [
    "purchase_frequency",
    "recency_days",
    "average_order_value",
    "average_discount",
    "total_revenue",
    "total_orders",
    "tenure_days"
]

X_train_selected = X_train[selected_features]
X_test_selected = X_test[selected_features]

# Numeric-only preprocessing
selected_preprocessor = StandardScaler()

selected_rf_model = Pipeline(
    steps=[
        ("scaler", selected_preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_split=10,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

# Train model
selected_rf_model.fit(X_train_selected, y_train)

# Predictions
selected_y_pred = selected_rf_model.predict(X_test_selected)

# Evaluate
print("\n========== SELECTED FEATURE RANDOM FOREST ==========")

print("Accuracy:",
      round(accuracy_score(y_test, selected_y_pred), 4))

print("Precision:",
      round(precision_score(y_test, selected_y_pred), 4))

print("Recall:",
      round(recall_score(y_test, selected_y_pred), 4))

print("F1 Score:",
      round(f1_score(y_test, selected_y_pred), 4))

print("ROC-AUC:",
      round(
          roc_auc_score(
              y_test,
              selected_rf_model.predict_proba(X_test_selected)[:, 1]
          ), 4
      ))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, selected_y_pred))



# ==========================================
# STEP 33: FEATURE SELECTION EXPERIMENT
# ==========================================

selected_features = [
    "purchase_frequency",
    "recency_days",
    "average_order_value",
    "average_discount",
    "total_revenue",
    "total_orders",
    "tenure_days"
]

X_train_selected = X_train[selected_features]
X_test_selected = X_test[selected_features]

# Numeric-only preprocessing
selected_preprocessor = StandardScaler()

selected_rf_model = Pipeline(
    steps=[
        ("scaler", selected_preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_split=10,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

# Train model
selected_rf_model.fit(X_train_selected, y_train)

# Predictions
selected_y_pred = selected_rf_model.predict(X_test_selected)

# Evaluate
print("\n========== SELECTED FEATURE RANDOM FOREST ==========")

print("Accuracy:",
      round(accuracy_score(y_test, selected_y_pred), 4))

print("Precision:",
      round(precision_score(y_test, selected_y_pred), 4))

print("Recall:",
      round(recall_score(y_test, selected_y_pred), 4))

print("F1 Score:",
      round(f1_score(y_test, selected_y_pred), 4))

print("ROC-AUC:",
      round(
          roc_auc_score(
              y_test,
              selected_rf_model.predict_proba(X_test_selected)[:, 1]
          ), 4
      ))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, selected_y_pred))



# ==========================================
# STEP 34A: JUNE 2025 TRAINING SNAPSHOT
# ==========================================

june_snapshot = pd.Timestamp("2025-06-30")
june_outcome_start = pd.Timestamp("2025-07-01")
june_outcome_end = pd.Timestamp("2025-09-28")

# Historical delivered transactions up to June 30
june_historical = transactions[
    (transactions["order_status"] == "Delivered") &
    (transactions["order_date"] >= feature_start_date) &
    (transactions["order_date"] <= june_snapshot)
].copy()

# Delivered transactions during the next 90 days
june_future = transactions[
    (transactions["order_status"] == "Delivered") &
    (transactions["order_date"] >= june_outcome_start) &
    (transactions["order_date"] <= june_outcome_end)
].copy()

# Customers who signed up by June 30
june_eligible = customers[
    customers["signup_date"] <= june_snapshot
].copy()

# Keep only customers with at least one historical purchase
june_historical_ids = june_historical["customer_id"].unique()

june_eligible = june_eligible[
    june_eligible["customer_id"].isin(june_historical_ids)
].copy()

# Create churn labels
june_future_purchasers = june_future["customer_id"].unique()

june_eligible["churn"] = (
    ~june_eligible["customer_id"].isin(june_future_purchasers)
).astype(int)

print("\n========== JUNE TRAINING SNAPSHOT ==========")

print("Historical transactions:", len(june_historical))
print("Eligible customers:", len(june_eligible))
print("Future transactions:", len(june_future))

print("\nJune churn distribution:")
print(
    june_eligible["churn"]
    .value_counts()
    .sort_index()
)

print("\nJune churn percentage:")
print(
    june_eligible["churn"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# ==========================================
# STEP 34B: JUNE CUSTOMER FEATURES
# ==========================================

june_customer_features = (
    june_historical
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

# Recency as of June 30
june_customer_features["recency_days"] = (
    june_snapshot - june_customer_features["last_purchase"]
).dt.days

# Add signup date
june_customer_features = june_customer_features.merge(
    june_eligible[["customer_id", "signup_date"]],
    on="customer_id",
    how="left"
)

# Customer tenure as of June 30
june_customer_features["tenure_days"] = (
    june_snapshot - june_customer_features["signup_date"]
).dt.days

# Purchase frequency
june_customer_features["purchase_frequency"] = (
    june_customer_features["total_orders"] /
    (june_customer_features["tenure_days"] / 365).clip(lower=1/365)
)

# Average days between purchases
june_customer_features["days_between_purchases"] = (
    (june_customer_features["last_purchase"] -
     june_customer_features["first_purchase"]).dt.days /
    (june_customer_features["total_orders"] - 1).clip(lower=1)
)

print("\n========== JUNE CUSTOMER FEATURES ==========")

print(june_customer_features.head())

print("\nDataset shape:")
print(june_customer_features.shape)

print("\nMissing values:")
print(june_customer_features.isnull().sum())



# ==========================================
# STEP 34C: FINAL JUNE TRAINING DATASET
# ==========================================

june_modeling_data = june_customer_features.merge(
    june_eligible[
        ["customer_id", "age", "city", "region",
         "customer_segment", "churn"]
    ],
    on="customer_id",
    how="left"
)

# Remove identifiers and raw date columns
june_modeling_data = june_modeling_data.drop(
    columns=[
        "customer_id",
        "first_purchase",
        "last_purchase",
        "signup_date"
    ]
)

print("\n========== FINAL JUNE MODELING DATA ==========")

print(june_modeling_data.head())

print("\nDataset shape:")
print(june_modeling_data.shape)

print("\nData types:")
print(june_modeling_data.dtypes)

print("\nMissing values:")
print(june_modeling_data.isnull().sum())

print("\nChurn distribution:")
print(june_modeling_data["churn"].value_counts())



# ==========================================
# STEP 34D: TEMPORAL MODEL VALIDATION
# ==========================================

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Define predictors
numeric_features = [
    "total_orders",
    "total_revenue",
    "total_quantity",
    "average_order_value",
    "average_discount",
    "recency_days",
    "tenure_days",
    "age",
    "purchase_frequency",
    "days_between_purchases"
]

categorical_features = [
    "city",
    "region",
    "customer_segment"
]

all_features = numeric_features + categorical_features

# June training data
X_june = june_modeling_data[all_features]
y_june = june_modeling_data["churn"]

# September validation data
X_september = modeling_data[all_features]
y_september = modeling_data["churn"]

print("\n========== TEMPORAL DATA SHAPES ==========")
print("June training:", X_june.shape)
print("September validation:", X_september.shape)

# Preprocessing
temporal_preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            ),
            categorical_features
        )
    ]
)

# Random Forest pipeline
temporal_rf_model = Pipeline(
    steps=[
        ("preprocessor", temporal_preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_split=10,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

# Train on June
temporal_rf_model.fit(X_june, y_june)

print("\nModel trained on June data successfully!")

# Predict September
temporal_predictions = temporal_rf_model.predict(X_september)

temporal_probabilities = (
    temporal_rf_model.predict_proba(X_september)[:, 1]
)

# Evaluate
print("\n========== TEMPORAL VALIDATION RESULTS ==========")

print("Accuracy:",
      round(accuracy_score(y_september, temporal_predictions), 4))

print("Precision:",
      round(precision_score(y_september, temporal_predictions), 4))

print("Recall:",
      round(recall_score(y_september, temporal_predictions), 4))

print("F1 Score:",
      round(f1_score(y_september, temporal_predictions), 4))

print("ROC-AUC:",
      round(roc_auc_score(y_september, temporal_probabilities), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_september, temporal_predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_september,
        temporal_predictions,
        target_names=["Retained", "Churned"]
    )
)



from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

print("\n========== TEMPORAL THRESHOLD COMPARISON ==========")

for threshold in [0.30, 0.40, 0.50, 0.60]:

    threshold_predictions = (
        temporal_probabilities >= threshold
    ).astype(int)

    print(f"\nThreshold: {threshold}")

    print(
        "Precision:",
        round(
            precision_score(
                y_september,
                threshold_predictions
            ), 4
        )
    )

    print(
        "Recall:",
        round(
            recall_score(
                y_september,
                threshold_predictions
            ), 4
        )
    )

    print(
        "F1 Score:",
        round(
            f1_score(
                y_september,
                threshold_predictions
            ), 4
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_september,
            threshold_predictions
        )
    )



import os
import numpy as np
import pandas as pd

# Create customer-level predictions
customer_risk = pd.DataFrame({
    "customer_id": customer_features["customer_id"].values,
    "churn_probability": temporal_probabilities
})

# Apply the provisional threshold
customer_risk["predicted_churn"] = (
    customer_risk["churn_probability"] >= 0.30
).astype(int)

# Assign risk categories
customer_risk["risk_category"] = np.where(
    customer_risk["churn_probability"] >= 0.30,
    "High Risk",
    "Lower Risk"
)

# Sort highest-risk customers first
customer_risk = customer_risk.sort_values(
    "churn_probability",
    ascending=False
)

# Create reports folder if it doesn't exist
os.makedirs("../reports", exist_ok=True)

# Export predictions
customer_risk.to_csv(
    "../reports/customer_churn_risk_predictions.csv",
    index=False
)

print("\n========== CUSTOMER CHURN RISK REPORT ==========")

print(customer_risk.head(10))

print("\nRisk category distribution:")
print(customer_risk["risk_category"].value_counts())

print("\nPredicted churn distribution:")
print(customer_risk["predicted_churn"].value_counts())

print("\nFile saved successfully!")



# Add customer value information to the risk report

customer_risk = customer_risk.merge(
    customer_features[
        [
            "customer_id",
            "total_revenue",
            "total_orders",
            "recency_days",
            "average_order_value"
        ]
    ],
    on="customer_id",
    how="left"
)

# Create three risk levels
customer_risk["risk_level"] = np.select(
    [
        customer_risk["churn_probability"] >= 0.60,
        customer_risk["churn_probability"] >= 0.30
    ],
    [
        "High",
        "Medium"
    ],
    default="Low"
)

# Prioritize customers with high probability and high revenue
customer_risk = customer_risk.sort_values(
    ["churn_probability", "total_revenue"],
    ascending=[False, False]
)

# Save enriched report
customer_risk.to_csv(
    "../reports/customer_churn_risk_predictions.csv",
    index=False
)

print("\n========== ENRICHED CUSTOMER RISK REPORT ==========")

print(customer_risk.head(10).to_string(index=False))

print("\n========== RISK LEVEL DISTRIBUTION ==========")

print(customer_risk["risk_level"].value_counts())

print("\n========== HIGH RISK CUSTOMER VALUE ==========")

high_risk = customer_risk[
    customer_risk["risk_level"] == "High"
]

print("High-risk customers:", len(high_risk))

print(
    "Historical revenue:",
    round(high_risk["total_revenue"].sum(), 2)
)

print(
    "Average customer revenue:",
    round(high_risk["total_revenue"].mean(), 2)
)



# Calculate risk-weighted historical revenue
customer_risk["risk_weighted_revenue"] = (
    customer_risk["churn_probability"] *
    customer_risk["total_revenue"]
)

# Rank customers by business priority
customer_risk = customer_risk.sort_values(
    "risk_weighted_revenue",
    ascending=False
)

print("\n========== TOP 15 RETENTION PRIORITY CUSTOMERS ==========")

print(
    customer_risk[
        [
            "customer_id",
            "churn_probability",
            "total_revenue",
            "total_orders",
            "recency_days",
            "risk_level",
            "risk_weighted_revenue"
        ]
    ].head(15).to_string(index=False)
)

# Summarize customer value by risk level
risk_summary = (
    customer_risk
    .groupby("risk_level")
    .agg(
        customers=("customer_id", "count"),
        historical_revenue=("total_revenue", "sum"),
        average_revenue=("total_revenue", "mean"),
        risk_weighted_revenue=("risk_weighted_revenue", "sum")
    )
    .reset_index()
)

print("\n========== RISK LEVEL BUSINESS SUMMARY ==========")
print(risk_summary.to_string(index=False))

# Save final priority report
customer_risk.to_csv(
    "../reports/customer_retention_priority_list.csv",
    index=False
)

print("\nPriority report saved successfully!")



# ==========================================
# RETENTION CAMPAIGN BUSINESS IMPACT
# ==========================================

# Campaign assumptions - editable
target_customers = 200
incremental_retention_rate = 0.10
expected_90_day_revenue = 15000
contribution_margin = 0.25
contact_cost = 30
offer_cost_per_saved_customer = 500

# Select top priority customers
campaign_customers = customer_risk.head(
    target_customers
).copy()

actual_targeted = len(campaign_customers)

# Estimate incremental retained customers
expected_saved_customers = (
    actual_targeted * incremental_retention_rate
)

# Estimate revenue and contribution
expected_revenue = (
    expected_saved_customers * expected_90_day_revenue
)

expected_contribution = (
    expected_revenue * contribution_margin
)

# Campaign costs
total_contact_cost = actual_targeted * contact_cost

total_offer_cost = (
    expected_saved_customers * offer_cost_per_saved_customer
)

total_campaign_cost = (
    total_contact_cost + total_offer_cost
)

# Estimated profit impact
estimated_net_impact = (
    expected_contribution - total_campaign_cost
)

print("\n========== RETENTION CAMPAIGN SIMULATION ==========")

print("Customers targeted:", actual_targeted)

print(
    "Expected incremental retained customers:",
    round(expected_saved_customers, 1)
)

print("Expected revenue: ₹", round(expected_revenue, 2))

print(
    "Expected contribution: ₹",
    round(expected_contribution, 2)
)

print(
    "Contact cost: ₹",
    round(total_contact_cost, 2)
)

print(
    "Offer cost: ₹",
    round(total_offer_cost, 2)
)

print(
    "Total campaign cost: ₹",
    round(total_campaign_cost, 2)
)

print(
    "Estimated net impact: ₹",
    round(estimated_net_impact, 2)
)

if estimated_net_impact > 0:
    print("Scenario result: PROFITABLE")
else:
    print("Scenario result: NOT PROFITABLE")



# ==========================================
# RETENTION CAMPAIGN SENSITIVITY ANALYSIS
# ==========================================

retention_rates = [0.02, 0.05, 0.10, 0.15, 0.20]

sensitivity_results = []

for rate in retention_rates:

    saved_customers = target_customers * rate

    revenue = saved_customers * expected_90_day_revenue

    contribution = revenue * contribution_margin

    offer_cost = (
        saved_customers * offer_cost_per_saved_customer
    )

    campaign_cost = (
        target_customers * contact_cost + offer_cost
    )

    net_impact = contribution - campaign_cost

    roi = (net_impact / campaign_cost) * 100

    sensitivity_results.append({
        "retention_rate": rate * 100,
        "saved_customers": saved_customers,
        "revenue": revenue,
        "campaign_cost": campaign_cost,
        "net_impact": net_impact,
        "ROI": roi
    })

sensitivity_df = pd.DataFrame(sensitivity_results)

print("\n========== CAMPAIGN SENSITIVITY ANALYSIS ==========")

print(sensitivity_df.round(2).to_string(index=False))

sensitivity_df.to_csv(
    "../reports/campaign_sensitivity_analysis.csv",
    index=False
)

print("\nSensitivity report saved successfully!")



import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("../visualizations", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Net impact chart
plt.figure(figsize=(10, 6))

sns.barplot(
    data=sensitivity_df,
    x="retention_rate",
    y="net_impact"
)

plt.title("Estimated Net Campaign Impact by Retention Rate")
plt.xlabel("Incremental Retention Rate (%)")
plt.ylabel("Estimated Net Impact (INR)")

plt.tight_layout()

plt.savefig(
    "../visualizations/campaign_net_impact.png",
    dpi=300
)

plt.close()


# 2. ROI chart
plt.figure(figsize=(10, 6))

sns.lineplot(
    data=sensitivity_df,
    x="retention_rate",
    y="ROI",
    marker="o"
)

plt.title("Campaign ROI Sensitivity Analysis")
plt.xlabel("Incremental Retention Rate (%)")
plt.ylabel("Estimated ROI (%)")

plt.tight_layout()

plt.savefig(
    "../visualizations/campaign_roi.png",
    dpi=300
)

plt.close()


# 3. Saved customers chart
plt.figure(figsize=(10, 6))

sns.barplot(
    data=sensitivity_df,
    x="retention_rate",
    y="saved_customers"
)

plt.title("Expected Retained Customers by Retention Rate")
plt.xlabel("Incremental Retention Rate (%)")
plt.ylabel("Expected Retained Customers")

plt.tight_layout()

plt.savefig(
    "../visualizations/campaign_saved_customers.png",
    dpi=300
)

plt.close()


print("\n========== CAMPAIGN CHARTS ==========")

for filename in [
    "campaign_net_impact.png",
    "campaign_roi.png",
    "campaign_saved_customers.png"
]:
    path = "../visualizations/" + filename
    print(filename, ":", os.path.exists(path))

print("\nAll campaign charts generated!")
