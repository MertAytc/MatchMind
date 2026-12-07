# XGBoost / LightGBM — Kaggle CPU Run (Person 2)

- Kernel: https://www.kaggle.com/code/mertayta/xgboost-lightgbm-bet365-person-2-20261206
- Data: Bet365 train/test parquet and original masks; 50,365 train, 12,592 test rows; 36 features (25 numeric, 11 categorical).
- Mean numerical and most-frequent categorical imputation, learned inside each fold training set; validation transformed only. Same five expanding chronological folds for both models.
- Optuna TPE: 15 sequential trials per model; CPU, 4 threads; Python 3.13.18, XGBoost 3.4.1, LightGBM 4.6.0, scikit-learn 1.6.1.
- The test set was excluded from CV/Optuna and evaluated once after tuning. Kaggle dataset is private; source/license provenance was not established in project materials, so metadata uses unknown.

## Five-fold temporal CV

| Model | Accuracy (mean ± SD) | Macro-F1 (mean ± SD) | Macro ROC-AUC (mean ± SD) |
|---|---:|---:|---:|
| Xgboost | 0.4966 ± 0.0087 | 0.4293 ± 0.0064 | 0.6409 ± 0.0106 |
| Lightgbm | 0.4912 ± 0.0179 | 0.4303 ± 0.0128 | 0.6364 ± 0.0121 |

### Fold accuracy and macro-F1

| Model / metric | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---:|---:|---:|---:|---:|
| Xgboost Accuracy | 0.4913 | 0.4877 | 0.4923 | 0.5038 | 0.5078 |
| Xgboost Macro-F1 | 0.4382 | 0.4247 | 0.4241 | 0.4341 | 0.4255 |
| Lightgbm Accuracy | 0.4761 | 0.4823 | 0.4776 | 0.5036 | 0.5164 |
| Lightgbm Macro-F1 | 0.4270 | 0.4253 | 0.4132 | 0.4438 | 0.4422 |

## Final holdout test (one evaluation/model)

| Model | Accuracy | Macro-F1 | Macro precision | Macro recall | OVR macro ROC-AUC | Macro average precision |
|---|---:|---:|---:|---:|---:|---:|
| Xgboost | 0.4955 | 0.4212 | 0.4384 | 0.4382 | 0.6385 | 0.4725 |
| Lightgbm | 0.4913 | 0.4178 | 0.4329 | 0.4348 | 0.6336 | 0.4684 |

## Best Optuna parameters

- Xgboost: CV macro-F1=0.4293; {"n_estimators": 400, "max_depth": 8, "learning_rate": 0.10790061933340454, "min_child_weight": 3.0049873591901566, "subsample": 0.7046065241548528, "colsample_bytree": 0.7045980821176709, "reg_lambda": 0.13066739238053282}
- Lightgbm: CV macro-F1=0.4303; {"n_estimators": 900, "num_leaves": 47, "learning_rate": 0.09879582495227311, "max_depth": 9, "min_child_samples": 20, "subsample": 0.8433058476586844, "colsample_bytree": 0.6917116544819939, "reg_lambda": 2.896729432840748}

## Interpretation

XGBoost has a small holdout advantage in accuracy and macro-F1, while LightGBM's selected CV macro-F1 is higher by about 0.001. The difference is small relative to fold variability; neither model is clearly superior. Both provide moderate three-class performance, and the draw class is hardest in the confusion matrices.
The initial kernel attempt failed before training because the new dataset had not mounted yet. Version 2 resolved the mounted path and completed. Only version 2 results are reported.

## Outputs

- CV: cv_fold_metrics.csv, cv_summary_mean_std.csv, fold_date_ranges.csv
- Tuning: xgboost_optuna_trials.csv, lightgbm_optuna_trials.csv, best_parameters.json
- Holdout: final_test_metrics.csv, final_test_predictions.csv, both confusion CSV files
- Diagnostics: feature_importance.csv, resource_log.jsonl, runtime_versions.json, upload_file_hashes.csv
- Plots: plots/cv_accuracy_macro_f1.png, plots/final_test_roc_pr.png, plots/final_test_confusion_matrices.png, plots/feature_importance_top20.png
