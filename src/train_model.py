
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# Load cleaned dataset
df = pd.read_csv("data/heart_disease_cleaned.csv")

# Separate features and target
X = df.drop("target", axis=1)
y = df["target"]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# Create reports folder
Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

results = []

# Train and evaluate models
for name, model in models.items():
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print(f"\n{name}")
    print("Accuracy:", round(accuracy, 3))
    print(classification_report(y_test, predictions, zero_division=0))

# Save comparison results
results_df = pd.DataFrame(results)
results_df.to_csv("reports/model_comparison.csv", index=False)

# Select best model based on accuracy
best_name = results_df.loc[
    results_df["Accuracy"].idxmax(), "Model"
]

best_model = models[best_name]
joblib.dump(best_model, "models/heart_disease_model.pkl")

print("\nModel comparison:")
print(results_df)

print("\nBest model:", best_name)
print("Saved model to models/heart_disease_model.pkl")
