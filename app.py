
import streamlit as st
import pandas as pd
import joblib
import os

# --------------------------------
# STEP 1: Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# --------------------------------
# STEP 2: Load Trained Model
# --------------------------------

MODEL_PATH = "models/heart_disease_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Run train_model.py first.")
    st.stop()

model = load_model()

# --------------------------------
# STEP 3: Application Header
# --------------------------------

st.title("❤️ Heart Disease Prediction System")

st.write(
    "Educational machine learning application "
    "for exploring heart disease classification."
)

st.divider()

st.info(
    "This application is for educational purposes only. "
    "It cannot diagnose heart disease or replace medical advice."
)

# --------------------------------
# STEP 4: Patient Information Form
# --------------------------------

st.subheader("Enter Patient Health Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=45
        )

        sex = st.selectbox(
            "Sex (dataset coding)",
            options=[0, 1],
            format_func=lambda x: (
                "Female (0)" if x == 0 else "Male (1)"
            )
        )

        cp = st.selectbox(
            "Chest Pain Type",
            [1, 2, 3, 4]
        )

        trestbps = st.number_input(
            "Resting Blood Pressure",
            min_value=50,
            max_value=250,
            value=120
        )

        chol = st.number_input(
            "Cholesterol",
            min_value=50,
            max_value=700,
            value=200
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            [0, 1]
        )

        restecg = st.selectbox(
            "Resting ECG",
            [0, 1, 2]
        )

    with col2:

        thalach = st.number_input(
            "Maximum Heart Rate Achieved",
            min_value=50,
            max_value=250,
            value=150
        )

        exang = st.selectbox(
            "Exercise Induced Angina",
            [0, 1]
        )

        oldpeak = st.number_input(
            "ST Depression (oldpeak)",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )

        slope = st.selectbox(
            "Slope",
            [1, 2, 3]
        )

        ca = st.selectbox(
            "Number of Major Vessels",
            [0, 1, 2, 3]
        )

        thal = st.selectbox(
            "Thalassemia",
            [3, 6, 7]
        )

    submitted = st.form_submit_button(
        "Predict Heart Disease",
        use_container_width=True
    )

# --------------------------------
# STEP 5: Prediction
# --------------------------------

if submitted:

    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error(
            "The model classified this input "
            "as belonging to the disease-present class."
        )

    else:

        st.success(
            "The model classified this input "
            "as belonging to the no-disease class."
        )

    st.metric(
        "Model-estimated probability of disease-present class",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    st.caption(
        "This probability is a model output, not a clinically "
        "validated estimate of an individual's actual risk."
    )
