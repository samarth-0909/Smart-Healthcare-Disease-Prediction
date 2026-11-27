
import pandas as pd
import matplotlib.pyplot as plt

# Load model results
results = pd.read_csv("reports/model_comparison.csv")

print(results)

# Plot accuracy comparison
plt.figure(figsize=(8, 5))
plt.bar(results["Model"], results["Accuracy"])

plt.title("Heart Disease Model Accuracy Comparison")
plt.xlabel("Machine Learning Model")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig("reports/model_accuracy_comparison.png")
plt.show()

print("Chart saved to reports/model_accuracy_comparison.png")
