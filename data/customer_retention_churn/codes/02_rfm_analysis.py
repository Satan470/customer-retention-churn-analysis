
import pandas as pd
import os

# Load transaction data
transactions = pd.read_csv("../data/transactions.csv")

# Convert order date
transactions["order_date"] = pd.to_datetime(
    transactions["order_date"]
)

# Keep only completed purchases
delivered_transactions = transactions[
    transactions["order_status"] == "Delivered"
].copy()

# Calculate customer metrics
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

# Calculate recency
analysis_date = pd.Timestamp("2025-12-31")

customer_metrics["recency_days"] = (
    analysis_date - customer_metrics["last_purchase"]
).dt.days

# Calculate average order value
customer_metrics["AOV"] = (
    customer_metrics["total_revenue"] /
    customer_metrics["total_orders"]
)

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

# Display results
print("\n========== RFM ANALYSIS ==========")

print(customer_metrics[
    ["customer_id", "R_score", "F_score",
     "M_score", "RFM_score"]
].head(15))

print("\nRFM score distribution:")
print(customer_metrics["RFM_score"].value_counts().sort_index())

print("\nTotal customers analyzed:", len(customer_metrics))
print("\nAverage customer revenue:",
      customer_metrics["total_revenue"].mean())



# Customer segmentation

def segment_customer(score):

    if score >= 13:
        return "Champions"

    elif score >= 10:
        return "Loyal"

    elif score >= 7:
        return "Potential Loyalists"

    elif score >= 5:
        return "At Risk"

    else:
        return "Hibernating"


customer_metrics["customer_segment"] = (
    customer_metrics["RFM_score"].apply(segment_customer)
)

# Segment analysis

segment_analysis = (
    customer_metrics
    .groupby("customer_segment")
    .agg(
        customers=("customer_id", "count"),
        average_revenue=("total_revenue", "mean"),
        total_revenue=("total_revenue", "sum"),
        average_orders=("total_orders", "mean")
    )
    .reset_index()
)

print("\n========== CUSTOMER SEGMENTATION ==========")

print(segment_analysis.to_string(index=False))

print("\nCustomer count by segment:")
print(customer_metrics["customer_segment"].value_counts())



# Save RFM analysis outputs

os.makedirs("../reports", exist_ok=True)

customer_metrics.to_csv(
    "../reports/customer_rfm_analysis.csv",
    index=False
)

segment_analysis.to_csv(
    "../reports/customer_segment_summary.csv",
    index=False
)

print("\nRFM files saved successfully!")

print("Customer RFM file:",
      os.path.exists("../reports/customer_rfm_analysis.csv"))

print("Segment summary file:",
      os.path.exists("../reports/customer_segment_summary.csv"))
