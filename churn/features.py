"""Feature engineering and preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly_spend", "num_services", "charge_increase"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "tenure_band",
]


class ChurnFeatures(BaseEstimator, TransformerMixin):
    """Adds business-meaningful features. Stateless, so it is safe inside cross-validation."""

    def fit(self, X: pd.DataFrame, y=None) -> ChurnFeatures:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["avg_monthly_spend"] = np.where(X["tenure"] > 0, X["TotalCharges"] / X["tenure"].clip(lower=1), X["MonthlyCharges"])
        # Positive when the current bill is above the customer's historical average: a price-rise signal.
        X["charge_increase"] = X["MonthlyCharges"] - X["avg_monthly_spend"]
        X["num_services"] = (X[SERVICE_COLS] == "Yes").sum(axis=1)
        X["tenure_band"] = pd.cut(X["tenure"], [-1, 6, 12, 24, 48, 100], labels=["0-6", "7-12", "13-24", "25-48", "49+"]).astype(str)
        return X


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )
