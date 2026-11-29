
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# --------------------------------
# STEP 1: Load cleaned dataset
# --------------------------------

df = pd.read_csv("data/cleaned_heart_disease.csv")

# Remove rows without a target
df = df.dropna(subset=["target"])

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# --------------------------------
# STEP 2: Separate features and target
# --------------------------------

X = df.drop("target", axis=1)
y = df["target"].astype(int)

print("\nInput features:")
print(X.columns.tolist())

print("\nTarget distribution:")
print(y.value_counts())


# --------------------------------
# STEP 3: Train-Test Split
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------
# STEP 4: Define preprocessing
# --------------------------------

numeric_features = [
    "age", "trestbps", "chol", "thalach", "oldpeak"
]

categorical_features = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])


# --------------------------------
# STEP 5: Define ML algorithms
# --------------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    "Support Vector Machine": SVC(
        probability=True,
        random_state=42
    )
}


# --------------------------------
# STEP 6: Cross-validation
# --------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

trained_models = {}
cv_results = {}

print("\nMODEL CROSS-VALIDATION RESULTS")

for name, algorithm in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", algorithm)
    ])

    recall_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="recall"
    )

    cv_results[name] = recall_scores.mean()

    print(
        f"{name}: Mean CV Recall = "
        f"{recall_scores.mean():.4f}"
    )

    # Fit model using complete training data
    pipeline.fit(X_train, y_train)

    trained_models[name] = pipeline


# --------------------------------
# STEP 7: Select model using CV recall
# --------------------------------

best_model_name = max(cv_results, key=cv_results.get)

best_model = trained_models[best_model_name]

print("\nSelected model:", best_model_name)


# --------------------------------
# STEP 8: Evaluate all models
# on unseen test data
# --------------------------------

print("\nMODEL COMPARISON ON TEST DATA")

for name, model in trained_models.items():

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test, probabilities)

    print("\n", name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))


# --------------------------------
# STEP 9: Detailed evaluation
# of selected model
# --------------------------------

y_pred = best_model.predict(X_test)

print("\nBEST MODEL:", best_model_name)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# --------------------------------
# STEP 10: Save trained model
# --------------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/heart_disease_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/heart_disease_model.pkl")

print("\nMODEL TRAINING COMPLETED!")
