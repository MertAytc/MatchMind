# Bet365 vs all bookmaker training data — Kaggle trial

This small experiment compares two training conditions for **Perceptron** and
**XGBoost**:

1. Train on Bet365 only.
2. Train on Bet365, Pinnacle, SBOBET and Singbet records that are strictly
   earlier than the Bet365 holdout boundary.

Both conditions use the same Bet365 chronological validation folds and the
same untouched Bet365 final test matches. Therefore the test answers whether
extra bookmaker histories improve predictions on the same Bet365 population.
The pooled model includes `bookmaker` as a categorical feature. It gives rows
from the same match weights that add up to one, so a fixture listed by several
providers is not counted as several independent matches.

## Kaggle files

- `kaggle_compare_perceptron_xgboost.ipynb` — import this notebook into Kaggle.
- `all_bookmakers_train_test_masks.zip` and the `.py` source — add both files
  to one Kaggle Dataset, then attach that dataset to the notebook. The ZIP contains each provider's
  chronological train/test parquet and the matching train/test masks.
- `kaggle_compare_perceptron_xgboost.py` — readable source version of the
  notebook experiment.

The notebook searches the attached Kaggle inputs for the ZIP, extracts it to
`/kaggle/working`, and starts the experiment. It uses CPU, limits each model to
four threads, and runs Optuna sequentially. Full settings are five expanding
time folds, 15 XGBoost trials per condition, and a 13-value Perceptron `eta0`
grid per condition. Set `PERSON2_SMOKE_MODE=1` only for a short pipeline check;
smoke scores are not project results.

## Integrity and test rules

- Only raw train files and their masks are used during cross-validation.
- Mean numeric and most-frequent categorical imputers, scaling and encoding
  are fitted on each fold's training rows only.
- Cross-provider `match_id` values must agree on kickoff time and target.
- All four train sources are filtered to dates strictly before the Bet365
  holdout starts. The shared kickoff at the original train/test boundary is
  excluded from training to avoid using a simultaneous match outcome.
- The same Bet365 validation rows and same Bet365 final test rows are used in
  both conditions. The test is opened only after both tuning stages finish.
- Pooled rows are weighted by inverse number of provider records per `match_id`.
- If a file, mask, schema, timestamp or class check fails, execution stops.

## Outputs

The run writes CV fold and summary CSVs, Optuna trials, selected settings,
Bet365 final test metrics and predictions, confusion matrices, data protocol
checks, resource logs, and a Macro-F1 comparison plot under
`/kaggle/working/all_bookmakers_comparison/`.

The trial compares adding all bookmakers **to the training data** while
predicting Bet365 matches. It does not train one separate classifier per
provider, and it does not evaluate on the other providers' holdout test rows.
