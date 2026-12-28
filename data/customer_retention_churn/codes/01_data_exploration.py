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



import pandas as pd
import os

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

# Inspect datasets
datasets = {
    "Customers": customers,
    "Products": products,
    "Transactions": transactions,
    "Marketing": marketing
}

for name, data in datasets.items():
    print(f"\n========== {name.upper()} INFO ==========")
    data.info()

# Missing value analysis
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

# Verify missing values
print("\nCUSTOMERS MISSING VALUES AFTER CLEANING:")
print(customers.isnull().sum())

print("\nMARKETING MISSING VALUES AFTER CLEANING:")
print(marketing.isnull().sum())

# Duplicate analysis
print("\n========== DUPLICATE ROW ANALYSIS ==========")

for name, data in datasets.items():
    print(f"{name} duplicate rows:", data.duplicated().sum())

print("\n========== DUPLICATE ID ANALYSIS ==========")

print("Duplicate Customer IDs:", customers["customer_id"].duplicated().sum())
print("Duplicate Product IDs:", products["product_id"].duplicated().sum())
print("Duplicate Transaction IDs:", transactions["transaction_id"].duplicated().sum())
print("Duplicate Campaign IDs:", marketing["campaign_id"].duplicated().sum())
