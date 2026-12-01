"""Score customers with the trained model."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .data import ROOT, clean

MODEL_PATH = ROOT / "models" / "churn_model.joblib"


def load_model(path: str | Path = MODEL_PATH) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError("No trained model found. Run `python -m churn.train` first.")
    return joblib.load(path)


def score(customers: pd.DataFrame, bundle: dict | None = None) -> pd.DataFrame:
    bundle = bundle or load_model()
    X = clean(customers).drop(columns=["Churn", "customerID"], errors="ignore")
    proba = bundle["pipeline"].predict_proba(X)[:, 1]
    return customers.assign(churn_probability=proba.round(4), high_risk=proba >= bundle["threshold"])
