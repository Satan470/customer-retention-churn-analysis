
import os
from datetime import date

os.makedirs("../reports", exist_ok=True)

report = """
# Customer Retention & Churn Analysis
## Executive Business Report

### 1. Project Overview

This project analyzes customer purchasing behavior and develops a
machine learning model to identify customers at risk of churn.

The project uses synthetic customer, transaction, product, and
marketing datasets.

### 2. Dataset Overview

- Customers: 1,500
- Products: 30
- Transactions: 13,059
- Marketing records: 6,756
- Eligible purchasing customers in September snapshot: 1,401

### 3. Churn Definition

Churn is defined as no delivered purchase during the 90-day
outcome period.

- Feature snapshot: September 30, 2025
- Outcome period: October 1 to December 29, 2025
- Retained customers: 810
- Churned customers: 591
- Observed churn rate: 42.18%

This is a behavioral churn proxy, not proof of permanent abandonment.

### 4. Model Development

Models explored:

- Logistic Regression
- Random Forest
- Feature importance analysis
- Permutation importance
- Threshold comparison
- Temporal validation

The selected temporal validation model was trained on the
June 2025 snapshot and evaluated on the September 2025 snapshot.

### 5. Temporal Validation Results

- Accuracy: 64.31%
- Precision: 59.42%
- Recall: 48.56%
- F1 Score: 53.45%
- ROC-AUC: 67.02%

Confusion matrix:

[[614, 196],
 [304, 287]]

The model identified 287 of 591 churners at the default
0.50 threshold.

### 6. Threshold Analysis

At a 0.30 threshold:

- Precision: 47.02%
- Recall: 86.63%
- F1 Score: 60.95%
- Churners detected: 512
- False positives: 577

A lower threshold detects more potential churners but increases
the number of retained customers incorrectly flagged.

The threshold should ultimately be selected using campaign
costs and business outcomes.

### 7. Customer Risk Segmentation

Using the 0.60 and 0.30 probability boundaries:

- High risk: 238 customers
- Medium risk: 851 customers
- Low risk: 312 customers

Historical revenue from high-risk customers:
₹67,65,810.79

This is historical revenue, not confirmed future revenue loss.

### 8. Retention Priority Analysis

Customers were ranked using:

Risk-weighted revenue =
Churn probability × Historical revenue

This helps prioritize customers by both churn probability
and historical customer value.

It is a prioritization proxy, not expected revenue loss.

### 9. Campaign Simulation

Illustrative assumptions:

- Target customers: 200
- Incremental retention rate: 10%
- Expected retained customers: 20
- Expected 90-day revenue per retained customer: ₹15,000
- Contribution margin: 25%
- Contact cost per customer: ₹30
- Offer cost per saved customer: ₹500

Estimated results:

- Expected revenue: ₹300,000
- Expected contribution: ₹75,000
- Total campaign cost: ₹16,000
- Estimated net impact: ₹59,000
- Estimated ROI: 368.75%

These are hypothetical scenario results, not measured campaign outcomes.

### 10. Recommendations

1. Prioritize customers using churn probability and historical value.
2. Test retention offers through controlled experiments.
3. Monitor recall, precision, F1, and ROC-AUC.
4. Reassess the churn model as customer behavior changes.
5. Improve the model with additional customer engagement and
   marketing features.
6. Validate probability calibration before treating scores
   as actual churn probabilities.

### 11. Limitations

- Dataset is synthetic.
- Churn is defined using a 90-day no-purchase proxy.
- Temporal validation includes customers who may appear in both
  snapshots.
- Marketing records end September 1, 2025, so late-period
  marketing activity is incomplete.
- Campaign profitability depends on hypothetical assumptions.
- Model performance is moderate and requires further validation.

### 12. Conclusion

This project demonstrates an end-to-end customer analytics
workflow, including data cleaning, exploratory analysis,
RFM segmentation, feature engineering, machine learning,
temporal validation, customer prioritization, and campaign
scenario analysis.

The results provide a foundation for data-driven customer
retention decisions.
"""

report_path = "../reports/executive_business_report.md"

with open(report_path, "w", encoding="utf-8") as file:
    file.write(report)

print("Executive report created:", os.path.exists(report_path))
print("Report path:", os.path.abspath(report_path))
print("Report size:", os.path.getsize(report_path), "bytes")
