
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load cleaned dataset
df = pd.read_csv("data/heart_disease_cleaned.csv")

# Create reports folder if it doesn't exist
Path("reports").mkdir(exist_ok=True)

# Display basic statistics
print("Dataset Summary:")
print(df.describe())

# Chart 1: Target distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="target")
plt.title("Heart Disease Distribution")
plt.xlabel("Heart Disease (0 = No, 1 = Yes)")
plt.ylabel("Number of Patients")
plt.savefig("reports/heart_disease_distribution.png")
plt.show()

# Chart 2: Age distribution
plt.figure(figsize=(7, 5))
sns.histplot(data=df, x="age", kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Patients")
plt.savefig("reports/age_distribution.png")
plt.show()

# Chart 3: Maximum heart rate by target
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="target", y="thalach")
plt.title("Maximum Heart Rate by Heart Disease Status")
plt.xlabel("Heart Disease (0 = No, 1 = Yes)")
plt.ylabel("Maximum Heart Rate")
plt.savefig("reports/heart_rate_by_disease.png")
plt.show()

print("\nEDA completed! Charts saved in the reports folder.")
