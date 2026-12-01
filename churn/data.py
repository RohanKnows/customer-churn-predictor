"""Load and clean the Telco churn dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telco_churn.csv"
TARGET = "Churn"
ID_COL = "customerID"


def load_raw(path: str | Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types and obvious data issues. Pure function: returns a new frame."""
    out = df.copy()
    # TotalCharges is text and blank for brand-new customers (tenure 0): they have been billed nothing yet.
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"].astype(str).str.strip().replace("", "0"), errors="coerce")
    out["TotalCharges"] = out["TotalCharges"].fillna(0.0)
    out["SeniorCitizen"] = out["SeniorCitizen"].map({0: "No", 1: "Yes"}).fillna(out["SeniorCitizen"].astype(str))
    if TARGET in out:
        out[TARGET] = (out[TARGET].astype(str).str.strip() == "Yes").astype(int)
    return out.drop_duplicates(subset=ID_COL) if ID_COL in out else out


def load_dataset(path: str | Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    df = clean(load_raw(path))
    return df.drop(columns=[TARGET, ID_COL]), df[TARGET]
