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
| `person3/` | TabNet and comparative diagnostics | Supplied aggregate results, TabNet workflow reconstruction, and verified four-model final-test ROC/PR figure |

## Person 3 source note

The supplied `MatchMind_TabNet_Git_Code.zip` adds two Python scripts and dependencies under `person3/code/`. Its own documentation calls this an **organized reconstruction**, not a byte-for-byte export of the original Kaggle notebook. The supplied metrics and plots were not reproduced by running this code during the update. A similarly named `student3.py` exists for an older 20,616-match dataset and remains excluded. See `person3/code/CODE_SOURCE_STATUS.md`.

## Reproducibility and data access

- Never commit raw, masked, imputed, or synthetic row-level datasets.
- Row-level prediction files and local model caches are omitted; aggregate metrics and figures are included.
- Person 1 scripts expect the original inputs under a local `data/` directory. Person 2's main runner expects `person2/data/train_test_split/` with the documented Bet365 train/test files and masks.
- Person 3's aggregate results and reconstruction source can be reviewed. Reproducing the archived run still requires the matching local parquet inputs and, for exact executed-cell provenance, the original Kaggle notebook.
- Do not combine scores from different dataset versions or evaluation protocols. Read each folder README before comparing metrics.

## Start here

1. Read `docs/assignment_requirements_summary.md`.
2. Read the README in the relevant person folder.
3. Supply the required local data files; data files are excluded from Git.
4. Use the matching report and CV/test results for that person's experiment.

## Repository hygiene

The `.gitignore` excludes datasets, virtual environments, caches, secrets, row-level predictions, logs, and unreviewed model binaries. Only code and selected aggregate results/figures are intended for GitHub.
