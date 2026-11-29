
import pandas as pd

# Step 1: Load dataset
df = pd.read_csv("data/heart_disease.csv")

print("Original Dataset Shape:", df.shape)

# Step 2: Display first 5 records
print("\nFirst 5 records:")
print(df.head())

# Step 3: Check dataset information
print("\nDataset Information:")
df.info()

# Step 4: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 5: Replace '?' with missing values
df = df.replace("?", pd.NA)

# Step 6: Convert columns into numeric format
for column in df.columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Step 7: Check duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# Step 8: Remove duplicate records
df = df.drop_duplicates()

# Step 9: Convert target into binary classification
df["target"] = (df["target"] > 0).astype(int)

# Step 10: Display target distribution
print("\nTarget Distribution:")
print(df["target"].value_counts())

# Step 11: Check missing values again
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Step 12: Save cleaned dataset
df.to_csv("data/cleaned_heart_disease.csv", index=False)

print("\nPreprocessing completed successfully!")
print("Cleaned Dataset Shape:", df.shape)
