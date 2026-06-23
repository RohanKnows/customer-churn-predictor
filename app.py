import streamlit as st
import pandas as pd
import joblib
import os

# 1. Look for the model directly in the same folder as app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "churn_model.pkl")

st.title("📊 Telecom Customer Churn Predictor")
st.write("This app uses a Machine Learning model to calculate the risk of a customer leaving your service.")

st.markdown("---")
st.subheader("🔮 Input Customer Metrics")

tenure = st.slider("Customer Tenure (How many months have they stayed?)", 1, 72, 12)
monthly_charges = st.slider("Monthly Charges ($)", 10.0, 150.0, 50.0)
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

contract_map = {'Month-to-month': 1, 'One year': 2, 'Two year': 3}
contract_code = contract_map[contract]

st.markdown("---")

if st.button("Run Churn Analysis"):
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        
        input_data = pd.DataFrame([[tenure, monthly_charges, contract_code]], 
                                  columns=['Tenure', 'MonthlyCharges', 'Contract_Code'])
        
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        churn_chance = probabilities[1] * 100
        
        if prediction == 1:
            st.error(f"⚠️ **High Churn Risk!** This customer has a **{churn_chance:.1f}%** probability of leaving.")
        else:
            st.success(f"✅ **Low Risk / Stable.** This customer has a **{churn_chance:.1f}%** chance of leaving.")
            
    else:
        st.error("❌ Error: Could not find 'churn_model.pkl' on the server. Please ensure it is uploaded to the main GitHub folder.")
