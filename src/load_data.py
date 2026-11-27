import pandas as pd

#column names for the Cleveland Heart Disease dataset
columns = [
    "age", "sex", "cp", "trestbps", "chol", 
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

#Load the dataset
df = pd.read_csv(
    "data/heart_disease.csv",
    names=columns,
    na_values="?"
)

#Display basic information 
print("Dataset loaded successfully!")

print("\nFirst 5 rows")
print(df.head())

print(f"\nDataset shape: {df.shape[0]} rows, {df.shape[1]} columns")

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nTarget distribution:")
print(df["target"].value_counts())