
from ucimlrepo import fetch_ucirepo
import pandas as pd
import os

# Step 1: Fetch the Heart Disease dataset
heart_disease = fetch_ucirepo(id=45)

# Step 2: Extract features and target
X = heart_disease.data.features
y = heart_disease.data.targets

# Step 3: Combine features and target
df = X.copy()
df["target"] = y.iloc[:, 0]

# Step 4: Create data folder if it doesn't exist
os.makedirs("data", exist_ok=True)

# Step 5: Save dataset as CSV
df.to_csv("data/heart_disease.csv", index=False)

# Step 6: Display dataset information
print("Dataset downloaded successfully!")

print("\nDataset shape:")
print(df.shape)

print("\nFirst 5 records:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())
