# Customer Retention & Churn Analysis

## Project Overview
An end-to-end customer analytics and machine learning project focused on identifying customers at risk of churn, understanding purchasing behavior, and developing data-driven retention strategies.

The project uses Python, Pandas, NumPy, Matplotlib, Seaborn, and Scikit-learn.

**Note:** The datasets used in this project are synthetic and created for analytical and educational purposes.

## Business Objectives
- Analyze customer purchasing behavior.
- Identify customer retention and churn patterns.
- Build customer RFM segments.
- Develop a machine learning model to predict churn risk.
- Prioritize customers using churn probability and historical revenue.
- Simulate the potential financial impact of retention campaigns.

## Dataset Overview
| Dataset | Records |
|---|---:|
| Customers | 1,500 |
| Products | 30 |
| Transactions | 13,059 |
| Marketing | 6,756 |

## Key Analysis
- Data cleaning and validation
- Exploratory Data Analysis (EDA)
- RFM customer segmentation
- Customer feature engineering
- Logistic Regression and Random Forest
- Temporal model validation
- Churn probability and risk segmentation
- Campaign ROI and sensitivity analysis

## Model Results

**Temporal validation — Random Forest**

| Metric | Result |
|---|---:|
| Accuracy | 64.31% |
| Precision | 59.42% |
| Recall | 48.56% |
| F1 Score | 53.45% |
| ROC-AUC | 67.02% |

A 0.30 threshold increased recall to 86.63%, with precision of 47.02%. This threshold is exploratory and requires further independent validation.

## Business Findings
- Observed churn rate in the September snapshot: 42.18%.
- 238 customers classified as high risk.
- Customer prioritization combined churn probability with historical revenue.
- A hypothetical retention campaign produced an estimated ROI of 368.75% under the specified assumptions.

Campaign results are simulated, not actual measured outcomes.

## Tools & Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SQL
- Power BI

## Project Limitations
- Synthetic dataset.
- Churn is defined as no delivered purchase within a 90-day observation period.
- Temporal validation includes potentially overlapping customers across snapshots.
- Model performance is moderate.
- Campaign ROI depends on hypothetical assumptions.

## Conclusion
This project demonstrates an end-to-end customer analytics workflow, combining exploratory analysis, customer segmentation, machine learning, temporal validation, and business-focused retention recommendations.
# Customer Retention & Churn Analysis

## Project goal
Analyze customer purchasing behavior, retention, repeat purchasing, and churn risk using Python, SQL, and Power BI. A later phase will build a churn classification model.

## Dataset
This is a **synthetic learning dataset**, not real company/customer data.

Files:
- `customers.csv`: customer profile and signup information.
- `products.csv`: product catalogue, categories, prices, and costs.
- `transactions.csv`: transaction-level purchase records.
- `marketing.csv`: campaign channel and engagement records.

## Important modeling design
- Observation/snapshot date: **2025-09-30**.
- Feature history should use transactions and campaign activity on or before the snapshot date.
- Outcome window: **2025-10-01 through 2025-12-31**.
- For the modeling phase, define the churn outcome transparently (for example, no delivered purchase during the 90-day outcome window), and exclude customers who had not yet signed up by the snapshot date.
- Do not use outcome-window transactions or post-snapshot information as model features. That would cause data leakage.
- A customer with no purchase in the outcome window can be labeled churned for this project definition; this is a proxy, not proof that the customer permanently left.

## Financial fields
`net_revenue` is transaction revenue after discount. `unit_cost` is the per-unit cost. Product-level gross profit can be calculated as `net_revenue - quantity * unit_cost`. It excludes shipping, marketing, overhead, refunds, and other operating costs.

## Notes
The dataset contains a small amount of missing city and campaign channel data for cleaning practice. IDs are intended to be unique.
