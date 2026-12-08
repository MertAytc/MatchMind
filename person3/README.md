# Person 3 — TabNet and Comparative Diagnostics

## What is included

- `code/src/tabnet_pipeline.py`: supplied command-line utilities for missingness summaries, one fixed-parameter final holdout fit, Draw diagnostics, and fold-score comparison.
- `code/src/synthetic_analysis.py`: real-versus-synthetic numeric distributions and correlation-difference plots.
- `code/src/build_verified_combined_curves.py`: verified one-vs-rest ROC and Precision–Recall comparison from saved final-test scores.
- `code/requirements-person3.txt`: Python package list supplied with the code.
- `results/`: aggregate CV and final-test metrics, tables, and figures from `MatchMind_Person3_Final_Delivery.zip`.

The code is an **organized reconstruction** based on the recorded workflow and settings. It is not the original Kaggle notebook exported cell by cell. The upstream note and README are preserved under `code/`.

## Data expected locally

The scripts expect these files, which are deliberately not stored in Git:

```text
person3/data/bet365_train.parquet
person3/data/bet365_test.parquet
```

The tables should contain the 36 predictors listed in `tabnet_pipeline.py` and a `target` column with `Away Win`, `Draw`, and `Home Win` labels. The recorded split is 50,365 training rows and 12,592 final-test rows. The code does not download or recreate those input tables.

## Install and run

From the repository root:

```bash
python -m pip install -r person3/code/requirements-person3.txt
```

Install a PyTorch build appropriate for the machine separately when needed. Example commands:

```bash
python person3/code/src/tabnet_pipeline.py missingness --train person3/data/bet365_train.parquet --out person3/results/reproduced/missingness
python person3/code/src/tabnet_pipeline.py final-test --train person3/data/bet365_train.parquet --test person3/data/bet365_test.parquet --out person3/results/reproduced/final_test
python person3/code/src/tabnet_pipeline.py draw-diagnostics --predictions person3/results/reproduced/final_test/test_predictions.csv --out person3/results/reproduced/draw_diagnostics
python person3/code/src/synthetic_analysis.py --real person3/data/bet365_train.parquet --synthetic person3/data/smotenc_synthetic_only.parquet --out person3/results/reproduced/synthetic
```

`final-test` trains the fixed-parameter model and evaluates the holdout; it is a real model run and may take time. It was **not run while organizing this repository**. Do not use the final test set to tune parameters. The supplied script's final-test command reports metrics and writes row-level predictions locally; predictions are git-ignored.

The supplied code does **not** contain a 5-fold TabNet training loop. Its `compare` command only summarizes an existing fold-metrics CSV. It also does not generate the archived attention-mask, feature-importance, or ROC/PR figures. Those files remain available as supplied aggregate results, but this code package alone cannot reproduce them.

## Verified combined ROC / PR figure

`results/model_comparison/combined_roc_pr_verified.png` compares CatBoost, XGBoost, LightGBM, and TabNet using saved class scores on the same 12,592-match final holdout. The accompanying CSV contains class-wise ROC-AUC and average precision. The plotting script checks row counts, CatBoost/XGBoost/LightGBM `match_id` order, target order, score ranges, and probability sums. The TabNet file has no `match_id`; its target sequence was checked against the shared holdout.

Perceptron is omitted from these curves because its archived final output contains hard class labels only. ROC and PR curves need continuous scores. The old “LightGBM without odds/balanced” variants are also omitted because corresponding final-test score files were not present in the supplied packages. The dashed ROC diagonal is the chance reference; dotted PR lines show each test class prevalence.

To rebuild the figure, provide the external local score files and run:

```bash
python person3/code/src/build_verified_combined_curves.py \
  --catboost-predictions PATH_TO/person2/final/results/final_test_predictions.csv \
  --xgb-lightgbm-predictions PATH_TO/person2/kaggle_xgb_lightgbm/results/xgb_lightgbm_results/final_test_predictions.csv \
  --tabnet-zip PATH_TO/MatchMind_Person3_Final_Delivery.zip \
  --out-png person3/results/model_comparison/combined_roc_pr_verified.png \
  --metrics-csv person3/results/model_comparison/combined_roc_pr_verified_metrics.csv
```

## Recorded settings and results

The supplied README records 36 predictors (25 numeric, 11 categorical), target mapping `Away Win=0`, `Draw=1`, `Home Win=2`, and TabNet parameters `n_d=8`, `n_a=8`, `n_steps=5`, `gamma=1.3`, `lambda_sparse=0.0001`, `cat_emb_dim=1`, Adam learning rate `0.02`; final training used 24 epochs, batch size 1024, virtual batch size 128, and seed 42.

The archived results report CV Macro-F1 `0.3872 ± 0.0085` and final-test Accuracy `0.5215`, Macro-F1 `0.3837`, Weighted-F1 `0.4401`; Draw recall is `0.0000`. These are **previously supplied results**, not outputs reproduced by this repository update. See `results/` for the corresponding aggregate artifacts.

## Reproducibility limits

- Raw and prepared row-level data are not included.
- The reconstruction source was supplied separately and has not been run against the matching data in this update.
- The included code does not recreate the archived CV models or all archived diagnostic plots.
- The original Kaggle notebook is still needed for a cell-by-cell record of the exact executed workflow.
- Keep these results separate from other dataset versions and evaluation protocols.
