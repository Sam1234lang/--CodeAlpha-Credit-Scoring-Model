"""Simple Streamlit demo for the Credit Scoring Model."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "credit_scoring_model.joblib"

st.set_page_config(page_title="Credit Scoring Demo", page_icon="💳")
st.title("Credit Scoring Model")
st.caption("Educational demonstration using synthetic practice data.")

if not MODEL_PATH.exists():
    st.warning("Model file not found. First run: python train.py")
    st.stop()

model = joblib.load(MODEL_PATH)

st.write("Enter applicant details:")
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    annual_income = st.number_input("Annual income", min_value=0, value=50000, step=1000)
    loan_amount = st.number_input("Loan amount", min_value=0, value=15000, step=500)
with col2:
    credit_score = st.number_input("Credit score", min_value=300, max_value=850, value=650)
    existing_debt = st.number_input("Existing debt", min_value=0, value=8000, step=500)
    employment_years = st.number_input("Employment years", min_value=0, max_value=60, value=5)

if st.button("Predict creditworthiness"):
    applicant = pd.DataFrame([{
        "age": age,
        "annual_income": annual_income,
        "loan_amount": loan_amount,
        "credit_score": credit_score,
        "existing_debt": existing_debt,
        "employment_years": employment_years
    }])
    probability = float(model.predict_proba(applicant)[0, 1])
    prediction = int(model.predict(applicant)[0])
    st.subheader("Demo result")
    st.write("Model prediction:", "Creditworthy (class 1)" if prediction == 1 else "Not creditworthy (class 0)")
    st.metric("Estimated class-1 probability", f"{probability:.1%}")
    st.info("This is a classroom demo, not a real lending decision or financial assessment.")
