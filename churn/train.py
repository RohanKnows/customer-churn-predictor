"""Train and compare churn models with cross-validation, then evaluate the best on a held-out test set.

Usage: python -m churn.train            (writes models/ and reports/)
MLflow tracking is used automatically when the `mlflow` package is installed.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from .data import ROOT, load_dataset
from .drift import drift_report
from .evaluate import best_f1_threshold, classification_report
from .features import ChurnFeatures, preprocessor

SEED = 42
MODELS_DIR, REPORTS_DIR = ROOT / "models", ROOT / "reports"


def candidates() -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5),
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0,
            class_weight="balanced", random_state=SEED,
        ),
    }


def make_pipeline(model) -> Pipeline:
    return Pipeline([("features", ChurnFeatures()), ("prep", preprocessor()), ("model", model)])


def _mlflow():
    try:
        import mlflow

        mlflow.set_experiment("customer-churn")
        return mlflow
    except ImportError:
        return None


def main() -> dict:
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    mlflow = _mlflow()

    cv_results = {}
    for name, model in candidates().items():
        oof = cross_val_predict(make_pipeline(model), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        threshold = best_f1_threshold(y_train, oof)  # chosen on out-of-fold predictions, never on test data
        cv_results[name] = classification_report(y_train, oof, threshold)
        if mlflow:
            with mlflow.start_run(run_name=f"cv-{name}"):
                mlflow.log_params({"model": name, **{k: v for k, v in model.get_params().items() if np.isscalar(v)}})
                mlflow.log_metrics({f"cv_{k}": v for k, v in cv_results[name].items()})
        print(f"{name:24s} CV ROC-AUC {cv_results[name]['roc_auc']:.3f}  PR-AUC {cv_results[name]['pr_auc']:.3f}")

    best = max(cv_results, key=lambda n: cv_results[n]["roc_auc"])
    pipe = make_pipeline(candidates()[best]).fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    test = classification_report(y_test, proba, cv_results[best]["threshold"])

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipe, "threshold": test["threshold"], "model_name": best}, MODELS_DIR / "churn_model.joblib")
    X_train.to_parquet(MODELS_DIR / "reference.parquet") if _has_parquet() else X_train.to_csv(MODELS_DIR / "reference.csv", index=False)

    # Sanity check of the drift monitor: compare training data with the held-out test data (should be stable).
    drift = drift_report(X_train, X_test, ["tenure", "MonthlyCharges", "TotalCharges"])
    importance = _top_drivers(pipe, X_test, y_test)

    summary = {"best_model": best, "cv": cv_results, "test": test, "test_size": len(y_test), "drift": drift.to_dict("records"),
               "top_drivers": importance}
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    (REPORTS_DIR / "metrics.md").write_text(to_markdown(summary))
    if mlflow:
        with mlflow.start_run(run_name=f"final-{best}"):
            mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})
            mlflow.log_artifact(str(MODELS_DIR / "churn_model.joblib"))
            mlflow.log_artifact(str(REPORTS_DIR / "metrics.md"))
    print(to_markdown(summary))
    return summary


def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401

        return True
    except ImportError:
        return False


def _top_drivers(pipe: Pipeline, X: pd.DataFrame, y, n: int = 8) -> list[dict]:
    """Permutation importance on the raw input columns (what the business can act on)."""
    from sklearn.inspection import permutation_importance

    r = permutation_importance(pipe, X, y, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1)
    order = np.argsort(-r.importances_mean)[:n]
    return [{"feature": X.columns[i], "auc_drop": round(float(r.importances_mean[i]), 4)} for i in order]


def to_markdown(s: dict) -> str:
    lines = ["## Cross-validation (5-fold, training set)", "", "| Model | ROC-AUC | PR-AUC | F1 |", "|---|---|---|---|"]
    for name, m in s["cv"].items():
        flag = " (selected)" if name == s["best_model"] else ""
        lines.append(f"| {name}{flag} | {m['roc_auc']:.3f} | {m['pr_auc']:.3f} | {m['f1']:.3f} |")
    t = s["test"]
    lines += [
        "", f"## Held-out test set ({s['test_size']} customers, {t['base_rate']:.1%} churned)", "",
        "| Metric | Value |", "|---|---|",
        f"| ROC-AUC | {t['roc_auc']:.3f} |", f"| PR-AUC | {t['pr_auc']:.3f} |",
        f"| Decision threshold (from CV) | {t['threshold']:.2f} |",
        f"| Precision | {t['precision']:.3f} |", f"| Recall | {t['recall']:.3f} |", f"| F1 | {t['f1']:.3f} |",
        f"| Churners caught by contacting the riskiest 20% | {t['capture_top20']:.1%} (lift {t['lift_top20']:.2f}x) |",
        "", "## Top churn drivers (permutation importance, ROC-AUC drop)", "",
    ]
    lines += [f"- `{d['feature']}`: {d['auc_drop']:.4f}" for d in s["top_drivers"]]
    lines += ["", "## Drift check: train vs. test (PSI)", ""]
    lines += [f"- `{d['feature']}`: {d['psi']} ({d['status']})" for d in s["drift"]]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
