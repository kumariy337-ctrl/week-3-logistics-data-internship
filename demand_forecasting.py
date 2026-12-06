
# WEEK 3 PROJECT
# Predictive Modeling for Demand Forecasting in Logistics

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load Dataset
print("Loading Logistics Dataset...")

df = pd.read_csv(
    "DataCoSupplyChainDataset.csv",
    encoding="latin1"
)

# Step 2: Display Dataset Information
print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

# Step 3: Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 4: Convert Order Date
df["order date (DateOrders)"] = pd.to_datetime(
    df["order date (DateOrders)"],
    errors="coerce"
)

# Step 5: Remove Invalid Dates
df = df.dropna(subset=["order date (DateOrders)"])

# Step 6: Extract Month and Year
df["YearMonth"] = (
    df["order date (DateOrders)"]
    .dt.to_period("M")
)

# Step 7: Calculate Monthly Demand
monthly_demand = df.groupby("YearMonth")[
    "Order Item Quantity"
].sum().reset_index()

monthly_demand.columns = [
    "Month",
    "Total_Demand"
]

monthly_demand["Month"] = (
    monthly_demand["Month"].astype(str)
)

print("\nMonthly Demand:")
print(monthly_demand)

# Step 8: Save Processed Dataset
monthly_demand.to_csv(
    "monthly_demand.csv",
    index=False
)

print("\nMonthly demand dataset saved successfully!")

# Step 9: Visualize Monthly Demand
plt.figure(figsize=(12, 6))

plt.plot(
    monthly_demand["Month"],
    monthly_demand["Total_Demand"],
    marker="o"
)

plt.title("Monthly Demand in Logistics")
plt.xlabel("Month")
plt.ylabel("Total Demand (Quantity)")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.savefig("monthly_demand.png")
plt.show()

print("\nStep 3 completed successfully!")
