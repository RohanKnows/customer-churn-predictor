import streamlit as st
import pandas as pd
import joblib
import os

# 1. Automatically find the path to our saved AI model brain
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "models", "churn_model.pkl")

# 2. Set up the web page header text
st.title("📊 Telecom Customer Churn Predictor")
st.write("This app uses a Machine Learning model to calculate the risk of a customer leaving your service.")

st.markdown("---")

# 3. Create interactive user sliders and dropdowns
st.subheader("🔮 Input Customer Metrics")

tenure = st.slider("Customer Tenure (How many months have they stayed?)", 1, 72, 12)
monthly_charges = st.slider("Monthly Charges ($)", 10.0, 150.0, 50.0)
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

# Map the text selection back to numbers (1, 2, or 3) just like we trained the AI
contract_map = {'Month-to-month': 1, 'One year': 2, 'Two year': 3}
contract_code = contract_map[contract]

st.markdown("---")

# 4. Trigger the Prediction calculation when the button is clicked
if st.button("Run Churn Analysis"):
    if os.path.exists(model_path):
        # Load the model brain
        model = joblib.load(model_path)
        
        # Format the user inputs into a small table matching our training structure
        input_data = pd.DataFrame([[tenure, monthly_charges, contract_code]], 
                                  columns=['Tenure', 'MonthlyCharges', 'Contract_Code'])
        
        # Ask the AI to predict the answer (0 = Stay, 1 = Churn)
        prediction = model.predict(input_data)[0]
        
        # Calculate the exact percentages
        probabilities = model.predict_proba(input_data)[0]
        churn_chance = probabilities[1] * 100
        
        # 5. Display beautiful custom results to the user
        if prediction == 1:
            st.error(f"⚠️ **High Churn Risk!** This customer has a **{churn_chance:.1f}%** probability of leaving.")
        else:
            st.success(f"✅ **Low Risk / Stable.** This customer has a **{churn_chance:.1f}%** chance of leaving.")
            
    else:
        st.error("❌ Error: Could not find 'churn_model.pkl' in your models folder. Please run train.py first.")