"""
generate_sample_data.py
-----------------------
Utility to create a realistic sample sales dataset for pipeline testing.
Run once:  python generate_sample_data.py
"""

import os
import numpy as np
import pandas as pd

np.random.seed(42)

ROWS = 1_000

dates = pd.date_range(start="2023-01-01", periods=ROWS, freq="D")
categories = np.random.choice(
    ["Electronics", "Clothing", "Groceries", "Furniture", "Sports"], size=ROWS
)
regions = np.random.choice(
    ["North", "South", "East", "West", "Central"], size=ROWS
)
units_sold = np.random.randint(1, 500, size=ROWS).astype(float)
unit_price = np.round(np.random.uniform(5, 500, size=ROWS), 2)
revenue = np.round(units_sold * unit_price, 2)
discount = np.round(np.random.uniform(0, 0.4, size=ROWS), 2)
customer_age = np.random.randint(18, 70, size=ROWS).astype(float)
satisfaction = np.round(np.random.uniform(1, 5, size=ROWS), 1)

# Inject realistic imperfections
missing_indices = np.random.choice(ROWS, size=50, replace=False)
units_sold[missing_indices[:20]] = np.nan
customer_age[missing_indices[20:35]] = np.nan
satisfaction[missing_indices[35:]] = np.nan

# Inject outliers
outlier_indices = np.random.choice(ROWS, size=10, replace=False)
revenue[outlier_indices] = revenue[outlier_indices] * 20

df = pd.DataFrame({
    "date": dates,
    "category": categories,
    "region": regions,
    "units_sold": units_sold,
    "unit_price": unit_price,
    "revenue": revenue,
    "discount": discount,
    "customer_age": customer_age,
    "satisfaction_score": satisfaction,
})

# Add a handful of duplicate rows
dup_indices = np.random.choice(ROWS, size=15, replace=False)
df = pd.concat([df, df.iloc[dup_indices]], ignore_index=True)

os.makedirs("data/raw", exist_ok=True)
df.to_csv("data/raw/sample_sales.csv", index=False)
print(f"[OK] Sample dataset saved -> data/raw/sample_sales.csv  ({len(df)} rows)")
