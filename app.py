import streamlit as st
import pandas as pd
import joblib

from src.config import MODEL_PATH, SCALER_PATH, COLUMN_NAMES


# -------------------------------------------------------
# Page Configuration
# -------------------------------------------------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Heart Disease Prediction")
st.write(
    "This application predicts whether a patient is likely to have heart disease."
)

# -------------------------------------------------------
# Load Model and Scaler
# -------------------------------------------------------

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


model, scaler = load_model()

# -------------------------------------------------------
# Sidebar
# -------------------------------------------------------

st.sidebar.header("About")

st.sidebar.write(
    """
    **Machine Learning Models Compared**
    - Logistic Regression
    - Decision Tree
    - Random Forest
    - Gradient Boosting
    - AdaBoost
    - Extra Trees
    - Support Vector Machine
    - KNN
    - Naive Bayes
    - XGBoost
    - CatBoost
    - LightGBM
    """
)

# -------------------------------------------------------
# Input Form
# -------------------------------------------------------

st.header("Enter Patient Details")

col1, col2 = st.columns(2)

with col1:

    age = st.number_input("Age", 20, 100, 50)

    sex = st.selectbox(
        "Sex",
        [0, 1],
        format_func=lambda x: "Female" if x == 0 else "Male"
    )

    cp = st.selectbox(
        "Chest Pain Type",
        [1, 2, 3, 4]
    )

    trestbps = st.number_input(
        "Resting Blood Pressure",
        80,
        250,
        120
    )

    chol = st.number_input(
        "Serum Cholesterol",
        100,
        600,
        200
    )

    fbs = st.selectbox(
        "Fasting Blood Sugar >120 mg/dl",
        [0, 1]
    )

    restecg = st.selectbox(
        "Resting ECG",
        [0, 1, 2]
    )

with col2:

    thalach = st.number_input(
        "Maximum Heart Rate",
        60,
        250,
        150
    )

    exang = st.selectbox(
        "Exercise Induced Angina",
        [0, 1]
    )

    oldpeak = st.number_input(
        "Oldpeak",
        0.0,
        10.0,
        1.0,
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
        "Thal",
        [3, 6, 7]
    )

# -------------------------------------------------------
# Prediction
# -------------------------------------------------------

if st.button("Predict"):

    patient_data = [
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalach,
        exang,
        oldpeak,
        slope,
        ca,
        thal
    ]

    input_df = pd.DataFrame(
        [patient_data],
        columns=COLUMN_NAMES[:-1]
    )

    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)[0]

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(scaled_input)[0][1]
    else:
        probability = None

    st.markdown("---")

    if prediction == 1:
        st.error("⚠️ Heart Disease Detected")
    else:
        st.success("✅ No Heart Disease Detected")

    if probability is not None:
        st.metric(
            "Prediction Confidence",
            f"{probability*100:.2f}%"
        )

    st.subheader("Input Summary")

    st.dataframe(input_df)