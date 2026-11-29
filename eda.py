
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load cleaned dataset
df = pd.read_csv("data/cleaned_heart_disease.csv")

# Set visualization style
sns.set_style("whitegrid")

print("Dataset Shape:", df.shape)
print("\nDataset Description:")
print(df.describe())

# Step 2: Age Distribution
plt.figure(figsize=(8, 5))

sns.histplot(data=df, x="age", bins=20, kde=True)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()


# Step 3: Target Distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="target")

plt.title("Heart Disease Distribution")
plt.xlabel("Target (0 = No Disease, 1 = Disease)")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.show()


# Step 4: Sex vs Heart Disease
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="sex", hue="target")

plt.title("Sex vs Heart Disease")
plt.xlabel("Sex (Dataset Coding)")
plt.ylabel("Number of Records")
plt.legend(title="Target")

plt.tight_layout()
plt.show()


# Step 5: Correlation Heatmap
plt.figure(figsize=(12, 9))

correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()
plt.show()


# Step 6: Cholesterol vs Target
plt.figure(figsize=(7, 5))

sns.boxplot(data=df, x="target", y="chol")

plt.title("Cholesterol vs Heart Disease Target")
plt.xlabel("Target (0 = No Disease, 1 = Disease)")
plt.ylabel("Cholesterol")

plt.tight_layout()
plt.show()


# Step 7: Maximum Heart Rate vs Target
plt.figure(figsize=(7, 5))

sns.boxplot(data=df, x="target", y="thalach")

plt.title("Maximum Heart Rate vs Target")
plt.xlabel("Target (0 = No Disease, 1 = Disease)")
plt.ylabel("Maximum Heart Rate")

plt.tight_layout()
plt.show()


print("\nEDA completed successfully!")
