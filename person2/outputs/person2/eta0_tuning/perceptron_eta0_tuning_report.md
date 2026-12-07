# Perceptron eta0 tuning — Person 2

The previous builder omitted eta0, so scikit-learn used its default eta0=1.0. This addendum tunes the Perceptron update step size explicitly without changing the previous source files or results.

## Protocol

- Python 3.12 environment; scikit-learn 1.9.1; CPU and sequential fits.
- Search metric: mean macro-F1 across the same five expanding chronological folds; candidate with the highest mean selected separately for Mean, KNN, and Iterative imputation. Exact score ties choose the largest eta0 on that plateau.
- Candidate grid: 1e-06, 3.16228e-06, 1e-05, 3.16228e-05, 0.0001, 0.000316228, 0.001, 0.00316228, 0.01, 0.0316228, 0.1, 0.316228, 1. Other Perceptron settings stay fixed: max_iter=1000, tol=0.001, alpha=0.0001, penalty=None, random_state=42.
- Existing fold caches were checked against the raw train target rows, row counts, feature order, and missing values. Imputers in those caches were trained only on the relevant fold training data. StandardScaler and OneHotEncoder are inside each Perceptron Pipeline and are fitted anew on that fold's training data.
- The test set was not read for tuning and no new final test evaluation was run.

## Best eta0 by imputation

| Imputation | Best eta0* | Tuned accuracy ± SD | Default accuracy | Δ accuracy | Tuned macro-F1 ± SD | Default macro-F1 | Δ macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean | 0.003162 | 0.4177 ± 0.0338 | 0.3995 | +0.0183 | 0.4064 ± 0.0235 | 0.3692 | +0.0373 |
| Knn | 0.003162 | 0.3921 ± 0.0265 | 0.4098 | -0.0176 | 0.3870 ± 0.0284 | 0.3622 | +0.0248 |
| Iterative | 0.003162 | 0.3992 ± 0.0210 | 0.4381 | -0.0389 | 0.3817 ± 0.0080 | 0.3808 | +0.0010 |

## Interpretation and limitation

*For KNN and Iterative, several small eta0 values from 0.000001 through 0.003162 produced exactly the same fold metrics. The reported rate is the largest eta0 on that plateau; the data do not identify a unique optimum.
eta0 is the step size in the Perceptron update. A larger value makes each update stronger; a smaller value makes updates more gradual. The selected value is data- and imputation-dependent, so one universal rate is not assumed. Accuracy decreased for KNN and Iterative because macro-F1 was the tuning objective.
The same five CV folds select eta0 and report the tuning score; those CV means can therefore be mildly optimistic. The final test was kept untouched. For a strictly unbiased tuned-CV estimate, a nested temporal CV would be needed.

## Files

- results/perceptron_eta0_summary.csv: all 13 rates × 5 folds × 3 imputation methods.
- results/perceptron_eta0_trial_fold_metrics.csv: fold-level metrics for each candidate.
- results/perceptron_eta0_best_by_imputation.csv and perceptron_eta0_best_params.json: selected rates and scores.
- results/perceptron_eta0_selected_fold_metrics.csv: fold scores at each method's selected rate.
- results/perceptron_default_eta0_baseline.csv: prior default-rate CV baseline.
- figures/perceptron_eta0_macro_f1.png: tuning curve.
- perceptron_eta0_pipeline.py and tune_perceptron_eta0.py: reproducible implementation.
