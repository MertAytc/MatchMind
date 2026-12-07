# Assignment requirements and role map

Summary of the supplied `Tabular_Data_Classification_Project_HW.docx` (the original document is not redistributed in this repository).

## Shared requirements

- At least 20,000 observations and 20 features; at least 30% categorical/encoded features.
- At least 5% missingness, natural or systematically injected.
- Compare a baseline imputer with an advanced method such as KNN or Iterative/MICE.
- Generate synthetic data with two methods and assess fidelity/utility.
- Compare a Perceptron baseline, a GBDT model with tuning, and optionally TabNet.
- Use diagnostic plots: missingness, synthetic distributions, correlation differences, feature importance/attention masks, ROC/PR, and confusion matrices.

## Roles represented here

- **Person 1:** data quality, outliers/duplicates/validity, MVI, scaling, synthetic data generation, and quality evaluation.
- **Person 2:** Perceptron baseline, GBDT, Optuna/GridSearch, cross-validation, and model evaluation.
- **Person 3:** TabNet and comparative visual diagnostics.

The role map is based on the assignment; this repository records only files and outputs that were actually available in the supplied folders/ZIP. Missing source artifacts are explicitly identified instead of reconstructed as if original.
