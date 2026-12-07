# Raw Input vs Mean Imputation — Accuracy Comparison

## Protocol

- Dataset: Bet365 feature table before statistical imputation (50,365 train rows; 12,592 final test rows).
- Model: CatBoost using the same Mean-selected hyperparameters in both conditions; no separate tuning for the raw condition.
- Validation: same five expanding chronological folds.
- Raw condition: numeric missing values passed to CatBoost's native missing-value handling; missing categorical values represented by a fixed `__MISSING__` category.
- Prepared condition: numeric Mean and categorical most-frequent imputation fitted on each fold's training rows, then applied to validation rows.
- Final test was not used for tuning or selection. Each frozen condition was evaluated once.

## Results

| Evaluation | Raw input, no statistical imputation | Mean imputation | Difference (Mean − Raw) |
|---|---:|---:|---:|
| 5-fold CV accuracy, mean ± SD | 0.5148 ± 0.0111 | 0.5133 ± 0.0120 | −0.0015 (−0.15 pp) |
| 5-fold CV macro-F1, mean ± SD | 0.4217 ± 0.0062 | 0.4178 ± 0.0055 | −0.0039 |
| Final test accuracy | 0.5108 | 0.5133 | +0.0025 (+0.25 pp) |
| Final test macro-F1 | 0.4060 | 0.4097 | +0.0036 |

## Interpretation

The comparison does not show an accuracy increase in cross-validation: raw input is slightly higher by about 0.15 percentage points. On the final test, Mean imputation is higher by about 0.25 percentage points. These small, opposite-direction differences do not support a clear claim that data preparation increased accuracy. The defensible statement is that accuracy stayed similar; Mean imputation gave a very small gain on this test split, while raw input scored slightly higher across CV folds.

“Raw” here means the project’s already engineered 36-feature table before statistical imputation. It is not the untouched source match and odds tables. CatBoost can process numeric missing values directly; categorical missing values still need a consistent representation. Therefore this experiment compares two missing-value handling strategies while holding the model, features, folds, and hyperparameters fixed.

The project audit also found one training match and two test matches at the same kickoff time on the split boundary. The original split was kept, but this shared timestamp means strict temporal separation at that exact boundary cannot be guaranteed.

## Files

- `run_raw_vs_prepared.py` — independent comparison runner; does not edit source scripts or data.
- `cv_fold_metrics.csv` — all 10 fold results.
- `cv_summary.csv` — CV mean and standard deviation.
- `final_test_metrics.csv` — one-time final test metrics for each frozen condition.
- `fold_date_ranges.csv` — chronological fold date ranges.
- `experiment_metadata.json` — features, model parameters and handling details.
- `resource_log.jsonl` — available RAM checkpoints.
