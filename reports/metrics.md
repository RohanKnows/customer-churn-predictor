## Cross-validation (5-fold, training set)

| Model | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| logistic_regression (selected) | 0.847 | 0.658 | 0.639 |
| random_forest | 0.844 | 0.652 | 0.633 |
| hist_gradient_boosting | 0.837 | 0.643 | 0.632 |

## Held-out test set (1409 customers, 26.5% churned)

| Metric | Value |
|---|---|
| ROC-AUC | 0.845 |
| PR-AUC | 0.653 |
| Decision threshold (from CV) | 0.59 |
| Precision | 0.554 |
| Recall | 0.722 |
| F1 | 0.627 |
| Churners caught by contacting the riskiest 20% | 50.3% (lift 2.51x) |

## Top churn drivers (permutation importance, ROC-AUC drop)

- `tenure`: 0.1979
- `Contract`: 0.0425
- `InternetService`: 0.0303
- `TotalCharges`: 0.0257
- `MonthlyCharges`: 0.0239
- `StreamingMovies`: 0.0033
- `MultipleLines`: 0.0033
- `PaymentMethod`: 0.0029

## Drift check: train vs. test (PSI)

- `MonthlyCharges`: 0.0125 (stable)
- `TotalCharges`: 0.0076 (stable)
- `tenure`: 0.0067 (stable)
