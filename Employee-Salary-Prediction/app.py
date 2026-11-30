
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

MODEL_PATH = MODEL_DIR / "best_model.pkl"
FEATURES_PATH = MODEL_DIR / "feature_columns.pkl"
CLEAN_DATA_PATH = DATA_DIR / "cleaned_salary.csv"

# Page configuration
st.set_page_config(
    page_title="Indian Employee Salary Prediction",
    page_icon="💰",
    layout="centered"
)

# Load model and feature columns
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURES_PATH)
    return model, feature_columns

@st.cache_data
def load_dataset():
    return pd.read_csv(CLEAN_DATA_PATH)

model, feature_columns = load_model()
df = load_dataset()

# Title
st.title("Indian Employee Salary Prediction")

st.write(
    "Enter employee details to estimate annual salary "
    "using the trained Random Forest model."
)

st.info("Predicted salary will be displayed in Indian Rupees (INR).")

st.header("Employee Details")

# Input fields
job_title = st.selectbox(
    "Job Title",
    sorted(df["job_title"].dropna().unique())
)

role_family = st.selectbox(
    "Role Family",
    sorted(df["role_family"].dropna().unique())
)

seniority = st.selectbox(
    "Seniority",
    sorted(df["seniority"].dropna().unique())
)

experience_band = st.selectbox(
    "Experience Band",
    sorted(df["experience_band"].dropna().unique())
)

city = st.selectbox(
    "City",
    sorted(df["city"].dropna().unique())
)

# Predict salary
if st.button("Predict Salary", type="primary"):

    # Create input dataframe
    input_data = pd.DataFrame([{
        "job_title": job_title,
        "role_family": role_family,
        "seniority": seniority,
        "experience_band": experience_band,
        "city": city
    }])

    # Apply the same rare-category grouping used during training
    categorical_columns = [
        "job_title",
        "role_family",
        "seniority",
        "experience_band",
        "city"
    ]

    for column in categorical_columns:
        counts = df[column].value_counts()
        rare_values = counts[counts < 20].index

        if input_data.loc[0, column] in rare_values:
            input_data.loc[0, column] = "Other"

    # One-hot encode input
    input_encoded = pd.get_dummies(
        input_data,
        columns=categorical_columns,
        dtype="int8"
    )

    # Match the model's exact training features
    input_encoded = input_encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Predict
    prediction = model.predict(input_encoded)[0]

    # Display result
    st.success("Salary Prediction Completed!")

    st.metric(
        label="Estimated Annual Salary",
        value=f"₹ {prediction:,.2f}"
    )

    st.caption(
        "This is an estimated annual salary based on the "
        "project dataset, not a guaranteed salary offer."
    )
