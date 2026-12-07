# Person 2 — Perceptron, CatBoost/GBDT, Optuna and Cross-Validation

## Canonical code

- `outputs/person2/final/src/`: final fold-imputation, expanding-window CV, Perceptron pipeline, CatBoost pipeline, runner and output verification.
- `outputs/person2/eta0_tuning/`: Perceptron learning-rate search across 13 eta0 candidates.
- `outputs/person2/xgb_lightgbm/`: supplementary Kaggle XGBoost/LightGBM experiment and aggregate outputs.
- `outputs/person2/raw_vs_prepared_accuracy/`: raw-feature vs mean-imputation sensitivity comparison.
- `outputs/person2/synthetic_comparison/`: supplemental aggregate real-vs-synthetic diagnostics script.
- `outputs/person2/all_bookmakers_experiment/`: exploratory Perceptron/XGBoost comparison using all available bookmaker inputs; data archives and row-level predictions are not included.
- `code/additional_audits/`: integrity and bookmaker-comparison scripts.
- `code/legacy_pre_final/`: original Step 7 drafts retained for traceability; not the source of final reported scores.

The main runner expects this folder's local data at `data/train_test_split/` (the Bet365 train/test Parquet files and masks). Data is not included. Start from `outputs/person2/final/src/run_experiments.py` only after reviewing its README and installing the pinned dependencies. The original source scripts on the Desktop were not changed.

## Result policy

Included results are aggregate CV/final-test metrics, Optuna trial tables, confusion matrices, feature importance, reports and plots. Row-level predictions, fold match IDs, raw datasets, caches and resource logs are not published.

## Protocol

The main Bet365 run uses five expanding-window chronological folds. Imputation and learned preprocessing are fitted on fold-training data only. Test data is not used for Optuna or model selection. The final holdout metrics are kept separate from CV results. XGBoost/LightGBM, raw-vs-prepared, and all-bookmaker experiments are supplementary and must not be mixed with the primary CatBoost/Perceptron table unless their evaluation protocol is stated.
