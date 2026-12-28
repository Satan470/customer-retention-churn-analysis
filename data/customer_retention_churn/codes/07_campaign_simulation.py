
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

# ==========================================
# 1. LOAD CUSTOMER RISK REPORT
# ==========================================

risk_report = pd.read_csv(
    "../reports/customer_churn_risk_predictions.csv"
)

print("Risk report shape:", risk_report.shape)

print("\nFirst 5 customers:")
print(risk_report.head())

print("\nRisk category distribution:")
print(risk_report["risk_level"].value_counts())


# ==========================================
# 2. SELECT CAMPAIGN TARGET CUSTOMERS
# ==========================================

target_customers = 200

campaign_targets = (
    risk_report
    .sort_values(
        "risk_weighted_revenue",
        ascending=False
    )
    .head(target_customers)
    .copy()
)

print("\n========== CAMPAIGN TARGET SUMMARY ==========")

print("Selected customers:", len(campaign_targets))

print("\nRisk distribution:")
print(campaign_targets["risk_level"].value_counts())

print("\nAverage churn probability:",
      round(campaign_targets["churn_probability"].mean(), 4))

print("\nTotal historical revenue:",
      round(campaign_targets["total_revenue"].sum(), 2))

print("\nTop 10 campaign targets:")
print(
    campaign_targets[
        [
            "customer_id",
            "churn_probability",
            "total_revenue",
            "risk_level",
            "risk_weighted_revenue"
        ]
    ].head(10).round(2)
)



# ==========================================
# 3. CAMPAIGN BUSINESS ASSUMPTIONS
# ==========================================

target_customers = len(campaign_targets)

incremental_retention_rate = 0.10

expected_90_day_revenue = 15000

contribution_margin = 0.25

contact_cost_per_customer = 30

offer_cost_per_saved_customer = 500


# ==========================================
# 4. CALCULATE CAMPAIGN FINANCIAL IMPACT
# ==========================================

expected_saved_customers = (
    target_customers * incremental_retention_rate
)

expected_revenue = (
    expected_saved_customers * expected_90_day_revenue
)

expected_contribution = (
    expected_revenue * contribution_margin
)

contact_cost = (
    target_customers * contact_cost_per_customer
)

offer_cost = (
    expected_saved_customers * offer_cost_per_saved_customer
)

total_campaign_cost = contact_cost + offer_cost

net_impact = expected_contribution - total_campaign_cost

campaign_roi = (
    (net_impact / total_campaign_cost) * 100
)


# ==========================================
# 5. DISPLAY CAMPAIGN RESULTS
# ==========================================

print("\n========== CAMPAIGN FINANCIAL RESULTS ==========")

print("Target customers:", target_customers)

print("Expected saved customers:",
      expected_saved_customers)

print("Expected revenue:",
      round(expected_revenue, 2))

print("Expected contribution:",
      round(expected_contribution, 2))

print("Contact cost:",
      round(contact_cost, 2))

print("Offer cost:",
      round(offer_cost, 2))

print("Total campaign cost:",
      round(total_campaign_cost, 2))

print("Net financial impact:",
      round(net_impact, 2))

print("Campaign ROI:",
      round(campaign_roi, 2), "%")



# ==========================================
# 6. CAMPAIGN SENSITIVITY ANALYSIS
# ==========================================

retention_rates = [0.02, 0.05, 0.10, 0.15, 0.20]

sensitivity_results = []

for rate in retention_rates:

    saved_customers = target_customers * rate

    revenue = saved_customers * expected_90_day_revenue

    contribution = revenue * contribution_margin

    contact_cost = (
        target_customers * contact_cost_per_customer
    )

    offer_cost = (
        saved_customers * offer_cost_per_saved_customer
    )

    total_cost = contact_cost + offer_cost

    net_impact = contribution - total_cost

    roi = (net_impact / total_cost) * 100

    sensitivity_results.append({
        "retention_rate": rate * 100,
        "saved_customers": saved_customers,
        "revenue": revenue,
        "total_cost": total_cost,
        "net_impact": net_impact,
        "ROI": roi
    })


sensitivity_df = pd.DataFrame(sensitivity_results)

print("\n========== CAMPAIGN SENSITIVITY ANALYSIS ==========")

print(sensitivity_df.round(2))


# ==========================================
# 7. SAVE CAMPAIGN REPORTS
# ==========================================

os.makedirs("../reports", exist_ok=True)

# Save sensitivity analysis
sensitivity_df.to_csv(
    "../reports/campaign_sensitivity_analysis.csv",
    index=False
)

# Save selected campaign customers
campaign_targets.to_csv(
    "../reports/campaign_target_customers.csv",
    index=False
)


# Save main campaign summary
campaign_summary = pd.DataFrame({
    "metric": [
        "Target Customers",
        "Expected Saved Customers",
        "Expected Revenue",
        "Expected Contribution",
        "Contact Cost",
        "Offer Cost",
        "Total Campaign Cost",
        "Net Financial Impact",
        "Campaign ROI"
    ],
    "value": [
        target_customers,
        expected_saved_customers,
        expected_revenue,
        expected_contribution,
        contact_cost,
        offer_cost,
        total_campaign_cost,
        net_impact,
        campaign_roi
    ]
})

campaign_summary.to_csv(
    "../reports/campaign_financial_summary.csv",
    index=False
)


print("\n========== REPORT SAVING STATUS ==========")

print(
    "Sensitivity report:",
    os.path.exists("../reports/campaign_sensitivity_analysis.csv")
)

print(
    "Campaign targets:",
    os.path.exists("../reports/campaign_target_customers.csv")
)

print(
    "Financial summary:",
    os.path.exists("../reports/campaign_financial_summary.csv")
)



# ==========================================
# 8. CREATE CAMPAIGN VISUALIZATIONS
# ==========================================

os.makedirs("../visualizations", exist_ok=True)


# ------------------------------------------
# CHART 1: NET FINANCIAL IMPACT
# ------------------------------------------

plt.figure(figsize=(9, 5))

sns.barplot(
    data=sensitivity_df,
    x="retention_rate",
    y="net_impact"
)

plt.title("Campaign Net Financial Impact")
plt.xlabel("Incremental Retention Rate (%)")
plt.ylabel("Net Impact (₹)")
plt.tight_layout()

plt.savefig(
    "../visualizations/campaign_net_impact.png",
    dpi=300
)

plt.close()


# ------------------------------------------
# CHART 2: CAMPAIGN ROI
# ------------------------------------------

plt.figure(figsize=(9, 5))

sns.lineplot(
    data=sensitivity_df,
    x="retention_rate",
    y="ROI",
    marker="o"
)

plt.title("Campaign ROI Sensitivity Analysis")
plt.xlabel("Incremental Retention Rate (%)")
plt.ylabel("ROI (%)")
plt.tight_layout()

plt.savefig(
    "../visualizations/campaign_roi.png",
    dpi=300
)

plt.close()


# ------------------------------------------
# CHART 3: EXPECTED SAVED CUSTOMERS
# ------------------------------------------

plt.figure(figsize=(9, 5))

sns.barplot(
    data=sensitivity_df,
    x="retention_rate",
    y="saved_customers"
)

plt.title("Expected Saved Customers")
plt.xlabel("Incremental Retention Rate (%)")
plt.ylabel("Saved Customers")
plt.tight_layout()

plt.savefig(
    "../visualizations/campaign_saved_customers.png",
    dpi=300
)

plt.close()


# ==========================================
# 9. VERIFY VISUALIZATIONS
# ==========================================

print("\n========== VISUALIZATION STATUS ==========")

print(
    "Net impact chart:",
    os.path.exists("../visualizations/campaign_net_impact.png")
)

print(
    "ROI chart:",
    os.path.exists("../visualizations/campaign_roi.png")
)

print(
    "Saved customers chart:",
    os.path.exists("../visualizations/campaign_saved_customers.png")
)
