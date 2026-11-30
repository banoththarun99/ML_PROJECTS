import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Bank Customer Churn Prediction", page_icon="🏦", layout="centered")
MODEL_PATH = Path(__file__).parent / "models" / "best_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("Bank Customer Churn Prediction")
st.write("Enter customer details to estimate the likelihood of churn. This is a model estimate, not a guarantee.")

try:
    model = load_model()
except Exception as exc:
    st.error("Could not load models/best_model.pkl. Confirm that the saved model is included.")
    st.exception(exc)
    st.stop()

with st.form("customer_details"):
    st.subheader("Customer details")
    left, right = st.columns(2)
    with left:
        credit_score = st.number_input("Credit Score", 0, 1000, 650)
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.number_input("Age", 18, 120, 40)
        tenure = st.number_input("Tenure (years)", 0, 10, 5)
        balance = st.number_input("Account Balance", min_value=0.0, value=50000.0, step=1000.0)
        num_products = st.number_input("Number of Products", 1, 10, 2)
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
    with right:
        has_card = st.selectbox("Has Credit Card?", ["Yes", "No"])
        active_member = st.selectbox("Is Active Member?", ["Yes", "No"])
        salary = st.number_input("Estimated Salary", min_value=0.0, value=70000.0, step=1000.0)
        satisfaction = st.number_input("Satisfaction Score", 0, 10, 3)
        points = st.number_input("Point Earned", 0, 10000, 500, step=10)
        card_type = st.selectbox("Card Type", ["DIAMOND", "GOLD", "PLATINUM", "SILVER"])
    submitted = st.form_submit_button("Predict Churn", type="primary")

if submitted:
    customer = pd.DataFrame([{
        "CreditScore": credit_score,
        "Gender": 1 if gender == "Male" else 0,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": 1 if has_card == "Yes" else 0,
        "IsActiveMember": 1 if active_member == "Yes" else 0,
        "EstimatedSalary": salary,
        "Satisfaction Score": satisfaction,
        "Point Earned": points,
        "Geography_France": int(geography == "France"),
        "Geography_Germany": int(geography == "Germany"),
        "Geography_Spain": int(geography == "Spain"),
        "Card Type_DIAMOND": int(card_type == "DIAMOND"),
        "Card Type_GOLD": int(card_type == "GOLD"),
        "Card Type_PLATINUM": int(card_type == "PLATINUM"),
        "Card Type_SILVER": int(card_type == "SILVER"),
    }])
    prediction = int(model.predict(customer)[0])
    probabilities = model.predict_proba(customer)[0]
    churn_probability = float(probabilities[list(model.classes_).index(1)])

    st.subheader("Prediction")
    if prediction == 1:
        st.error("This customer is predicted to churn.")
    else:
        st.success("This customer is predicted to stay.")
    st.metric("Estimated churn probability", f"{churn_probability:.1%}")
    st.progress(churn_probability)
    st.caption("This probability is an estimate from the trained model.")
