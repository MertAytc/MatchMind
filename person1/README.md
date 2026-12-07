# Person 1 — Data Quality, Preparation, Imputation and Synthetic Data

## Code

`code/` contains the available project preparation scripts from the supplied `DataScience` folder: inspection, time checks, feature engineering, data-quality/outlier checks, train/test splitting, missingness, imputation evaluation/correction, and the two synthetic-data stages. These are preserved copies; source files on the Desktop were not modified.

Run scripts from this folder after placing the source data under a local `data/` directory with the expected filenames (`matches.parquet`, `odds_1x2.parquet`, and downstream generated files). The original datasets are not included.

## Results included

- `results/missingness/`: supplied missingness summary and heatmap.
- `results/synthetic_data_analysis/`: supplied SMOTENC/CTGAN distribution and correlation-difference plots.
- `results/synthetic_comparison_support/`: available aggregate real-vs-synthetic correlation comparison produced by a supplemental handoff analysis script in Person 2's folder.

No row-level real/synthetic data is included. The supplied latest artifacts do not include the full original fidelity/utility results table for every synthetic experiment; do not infer missing measurements from plots.

## Outlier interpretation

The project flags IQR extremes for review and retains values unless they are shown to be data errors. IQR flags are not, by themselves, evidence that an observation is invalid.
