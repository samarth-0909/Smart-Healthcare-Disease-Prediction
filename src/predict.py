import pandas as pd
import joblib

# Load the trained model
model = joblib.load("models/heart_disease_model.pkl")

# Sample patient data (13 features)
patient = pd.DataFrame([{
    "age": 55,
    "sex": 1,
    "cp": 2,
    "trestbps": 130,
    "chol": 250,
    "fbs": 0,
    "restecg": 1,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 1.0,
    "slope": 2,
    "ca": 0,
    "thal": 2
}])

# Make prediction
prediction = model.predict(patient)[0]

if prediction == 1:
    print("Model prediction: Heart disease detected")
else:
    print("Model prediction: No heart disease detected")

print("\nNote: This is an educational ML prediction,")
print("not a medical diagnosis.")