
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/heart_disease_model.pkl")

# Sample patient inputs
test_data = pd.DataFrame([
    {
        "age": 45,
        "sex": 1,
        "cp": 2,
        "trestbps": 120,
        "chol": 200,
        "fbs": 0,
        "restecg": 0,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 2,
        "ca": 0,
        "thal": 3
    }
])

# Make prediction
prediction = model.predict(test_data)

probability = model.predict_proba(test_data)

print("Prediction:", prediction[0])

print(
    "Probability of disease-present class:",
    round(probability[0][1] * 100, 2), "%"
)

print("\nModel testing completed!")
