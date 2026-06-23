import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# This automatically finds the exact folder where this train.py file is sitting
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, "data", "customers.csv")
model_path = os.path.join(BASE_DIR, "models", "churn_model.pkl")

# Double check safety test
if not os.path.exists(data_path):
    print(f"❌ Error: Could not find the data file at: {data_path}")
    print("Please check that your 'data' folder contains the file 'customers.csv'")
else:
    # 1. Load the data
    print("🔄 Loading customer data...")
    df = pd.read_csv(data_path)

    # 2. Prepare the data
    df['Contract_Code'] = df['Contract'].map({'Month-to-month': 1, 'One year': 2, 'Two year': 3})

    # 3. Separate Features from Target
    X = df[['Tenure', 'MonthlyCharges', 'Contract_Code']]
    y = df['Churn']

    # 4. Train Model
    print("🧠 Training the AI model...")
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)

    # 5. Save Model
    joblib.dump(model, model_path)
    print("✅ Success! Model trained and saved inside the 'models' folder.")
