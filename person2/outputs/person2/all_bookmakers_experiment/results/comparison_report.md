# Bet365-only vs pooled bookmaker training

This run trains Perceptron and XGBoost in two conditions. Both are validated on the same Bet365 temporal folds and evaluated on the same Bet365 holdout. The pooled condition uses only the other providers' training rows before the Bet365 holdout boundary.

## Cross-validation

| Model / metric | Bet365 only | All providers' train data | Difference |
|---|---:|---:|---:|
| Perceptron accuracy | 0.4336 | 0.4372 | +0.0036 |
| Perceptron macro_f1 | 0.4120 | 0.4057 | -0.0063 |
| Xgboost accuracy | 0.4963 | 0.5000 | +0.0037 |
| Xgboost macro_f1 | 0.4284 | 0.4215 | -0.0069 |

## Final Bet365 holdout

| Model / metric | Bet365 only | All providers' train data | Difference |
|---|---:|---:|---:|
| Perceptron accuracy | 0.4223 | 0.4355 | +0.0133 |
| Perceptron macro_f1 | 0.3449 | 0.3720 | +0.0271 |
| Xgboost accuracy | 0.4936 | 0.5028 | +0.0092 |
| Xgboost macro_f1 | 0.4178 | 0.4206 | +0.0028 |

A positive difference means the pooled-training condition scored higher on this metric. Use the final holdout rows as the main generalization comparison; CV scores were used for tuning and may be mildly optimistic.

The cross-provider data audit required matching kickoff times and targets for repeated match IDs. Training rows at or after the shared Bet365 boundary were excluded. Provider rows for one fixture received weights that sum to one. The test set was not used in tuning.

## Selected settings

```json
{
  "bet365_only": {
    "eta0": 0.0031622776601683794,
    "xgboost": {
      "n_estimators": 450,
      "max_depth": 7,
      "learning_rate": 0.12384500834722835,
      "min_child_weight": 7.140251539358404,
      "subsample": 0.678863427334573,
      "colsample_bytree": 0.7461542879574791,
      "reg_lambda": 0.36173683574837345
    }
  },
  "all_bookmakers_train": {
    "eta0": 1.0,
    "xgboost": {
      "n_estimators": 450,
      "max_depth": 8,
      "learning_rate": 0.18894840515050718,
      "min_child_weight": 7.1688723223751465,
      "subsample": 0.677531560171231,
      "colsample_bytree": 0.7158560528187786,
      "reg_lambda": 0.3386342397776432
    }
  }
}
```
