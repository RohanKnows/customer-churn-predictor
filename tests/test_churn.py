import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from churn.data import clean, load_dataset
from churn.drift import drift_report, psi
from churn.evaluate import best_f1_threshold, capture_at_top
from churn.features import ChurnFeatures, preprocessor
from churn.train import make_pipeline


@pytest.fixture(scope="module")
def data():
    return load_dataset()


def test_dataset_shape_and_target(data):
    X, y = data
    assert len(X) == 7043 and set(y.unique()) == {0, 1}
    assert X["TotalCharges"].isna().sum() == 0


def test_blank_total_charges_become_zero():
    df = pd.DataFrame({"customerID": ["a"], "TotalCharges": [" "], "SeniorCitizen": [1], "Churn": ["Yes"]})
    out = clean(df)
    assert out.loc[0, "TotalCharges"] == 0.0 and out.loc[0, "Churn"] == 1 and out.loc[0, "SeniorCitizen"] == "Yes"


def test_engineered_features(data):
    X, _ = data
    f = ChurnFeatures().transform(X.head(50))
    assert {"avg_monthly_spend", "num_services", "tenure_band", "charge_increase"} <= set(f.columns)
    assert f["num_services"].between(0, 8).all()


def test_preprocessor_has_no_missing_values(data):
    X, _ = data
    arr = preprocessor().fit_transform(ChurnFeatures().transform(X))
    assert not np.isnan(arr).any()


def test_pipeline_beats_chance(data):
    X, y = data
    pipe = make_pipeline(LogisticRegression(max_iter=1000)).fit(X.iloc[:5000], y.iloc[:5000])
    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(y.iloc[5000:], pipe.predict_proba(X.iloc[5000:])[:, 1]) > 0.8


def test_capture_at_top_perfect_ranking():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert capture_at_top(y, np.linspace(1, 0, 10), 0.2) == 1.0


def test_best_threshold_in_range():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    t = best_f1_threshold(y, np.clip(y * 0.6 + rng.random(500) * 0.4, 0, 1))
    assert 0.05 <= t <= 0.95


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 5000)) < 0.1
    assert psi(ref, rng.normal(1.5, 1, 5000)) > 0.25
    report = drift_report(pd.DataFrame({"x": ref}), pd.DataFrame({"x": ref + 2}), ["x"])
    assert report.loc[0, "status"] == "drift"
