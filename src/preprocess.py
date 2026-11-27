
import pandas as pd
from pathlib import Path

# Dataset column names
columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

# Load the original dataset
df = pd.read_csv(
    "data/heart_disease.csv",
    names=columns,
    na_values="?"
)

print("Original dataset shape:", df.shape)

# Handle missing values in ca and thal
df["ca"] = df["ca"].fillna(df["ca"].mode()[0])
df["thal"] = df["thal"].fillna(df["thal"].mode()[0])

# Convert target into binary classification
df["target"] = df["target"].apply(
    lambda value: 0 if value == 0 else 1
)

# Check missing values after cleaning
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# Check target distribution
print("\nBinary target distribution:")
print(df["target"].value_counts())

# Save the cleaned dataset
output_path = Path("data/heart_disease_cleaned.csv")
df.to_csv(output_path, index=False)

print("\nCleaned dataset saved to:", output_path)
print("Final dataset shape:", df.shape)
