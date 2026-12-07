# MatchMind — Football Match Outcome Classification

This repository organizes the available project code and aggregate results by team role: **Person 1**, **Person 2**, and **Person 3**.

## Project snapshot

- Target: Home Win / Draw / Away Win
- Main Bet365 experiment represented by the current handoff: **50,365 train + 12,592 final-test matches (62,957 total)**
- Main model inputs: engineered pre-match odds and related features
- The raw datasets are intentionally not included. Add the project data locally as described in each person's README.

## Team folders

| Folder | Responsibility | Contents |
|---|---|---|
| `person1/` | Data quality, feature preparation, imputation, synthetic data | Available preparation scripts, synthetic-data code, and supplied aggregate diagnostics |
| `person2/` | Perceptron, CatBoost/GBDT, Optuna, chronological CV | Final leakage-aware pipelines, tuning scripts, reports, aggregate metrics, and plots |
| `person3/` | TabNet and comparative diagnostics | Supplied TabNet/diagnostic results and a source-status note |

## Important source limitation

The supplied `MatchMind_Person3_Final_Delivery.zip` contains TabNet model artifacts, metrics, tables, and plots, but **does not contain the Python training source or notebook**. A similarly named `student3.py` exists for an older 20,616-match dataset; it is not included as the source of the current 62,957-match results because it does not match those results. See `person3/code/CODE_SOURCE_STATUS.md`.

## Reproducibility and data access

- Never commit raw, masked, imputed, or synthetic row-level datasets.
- Row-level prediction files and local model caches are omitted; aggregate metrics and figures are included.
- Person 1 scripts expect the original inputs under a local `data/` directory. Person 2's main runner expects `person2/data/train_test_split/` with the documented Bet365 train/test files and masks.
- Person 3's aggregate results can be reviewed, but the current TabNet training run cannot be reproduced from this repository until its matching source code and data preparation instructions are supplied.
- Do not combine scores from different dataset versions or evaluation protocols. Read each folder README before comparing metrics.

## Start here

1. Read `docs/assignment_requirements_summary.md`.
2. Read the README in the relevant person folder.
3. Supply the required local data files; data files are excluded from Git.
4. Use the matching report and CV/test results for that person's experiment.

## Repository hygiene

The `.gitignore` excludes datasets, virtual environments, caches, secrets, row-level predictions, logs, and unreviewed model binaries. Only code and selected aggregate results/figures are intended for GitHub.
