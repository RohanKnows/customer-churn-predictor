"""Streamlit app: `streamlit run app.py`. Trains the model on first launch if none is saved."""

import pandas as pd
import streamlit as st

from churn.predict import MODEL_PATH, load_model, score

st.set_page_config(page_title="Customer Churn Risk", layout="centered")
st.title("Customer churn risk")
st.caption("Model trained on the IBM Telco churn dataset (7,043 customers). See reports/metrics.md for evaluation.")


@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        from churn.train import main as train

        with st.spinner("Training the model for the first time..."):
            train()
    return load_model()


c1, c2 = st.columns(2)
tenure = c1.slider("Tenure (months)", 0, 72, 12)
monthly = c2.slider("Monthly charges (USD)", 18.0, 120.0, 70.0)
contract = c1.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
internet = c2.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
payment = c1.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
support = c2.selectbox("Tech support", ["No", "Yes", "No internet service"])
security = c1.selectbox("Online security", ["No", "Yes", "No internet service"])
paperless = c2.selectbox("Paperless billing", ["Yes", "No"])

customer = pd.DataFrame([{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": tenure,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": internet, "OnlineSecurity": security,
    "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": support, "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
    "MonthlyCharges": monthly, "TotalCharges": str(round(monthly * tenure, 2)),
}])

if st.button("Score customer", type="primary"):
    result = score(customer, get_model()).iloc[0]
    p = result["churn_probability"]
    (st.error if result["high_risk"] else st.success)(
        f"Churn probability: **{p:.0%}** - {'high risk, worth a retention offer' if result['high_risk'] else 'low risk'}"
    )
