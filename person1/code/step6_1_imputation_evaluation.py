
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer


# ==================================================
# 1. PATHS AND SETTINGS
# ==================================================

SPLIT_DIR = Path("data/train_test_split")
ORIGINAL_DIR = Path("data/model_a_categorical")
RESULT_DIR = Path("data/imputation_results/bet365")

OUTPUT_DIR = Path("data/imputation_evaluation/bet365")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ["mean", "knn", "iterative"]

RANDOM_STATE = 42
MICE_SAMPLE_SIZE = 10000
MICE_MAX_ITER = 30
MICE_TOL = 0.01


# ==================================================
# 2. LOAD DATA
# ==================================================

print("=" * 70)
print("STEP 6.1 - IMPUTATION EVALUATION")
print("=" * 70)

train_masked = pd.read_parquet(
    SPLIT_DIR / "bet365_train.parquet"
)

test_masked = pd.read_parquet(
    SPLIT_DIR / "bet365_test.parquet"
)

test_mask = pd.read_parquet(
    SPLIT_DIR / "bet365_test_mask.parquet"
)

original = pd.read_parquet(
    ORIGINAL_DIR / "bet365_features.parquet"
)

original_indexed = original.set_index("match_id")

original_test = (
    original_indexed
    .loc[test_masked["match_id"]]
    .reset_index()
)

assert original_test["match_id"].equals(
    test_masked["match_id"]
)

print("Original and test datasets aligned.")


# ==================================================
# 3. FEATURE SELECTION
# ==================================================

EXCLUDED_COLUMNS = [
    "bookmaker",
    "match_id",
    "first_odds_time",
    "last_odds_time",
    "kickoff_utc",
    "prediction_time",
    "target"
]

feature_cols = [
    col for col in test_masked.columns
    if col not in EXCLUDED_COLUMNS
]

numeric_cols = [
    col for col in feature_cols
    if pd.api.types.is_numeric_dtype(test_masked[col])
]

categorical_cols = [
    col for col in feature_cols
    if col not in numeric_cols
]

print("\nTotal features:", len(feature_cols))
print("Numeric features:", len(numeric_cols))
print("Categorical features:", len(categorical_cols))


# ==================================================
# 4. NUMERIC EVALUATION
# ==================================================

all_numeric_results = []

for method in METHODS:

    print("\nEvaluating:", method.upper())

    imputed_path = RESULT_DIR / f"{method}_test.parquet"

    if not imputed_path.exists():
        raise FileNotFoundError(
            f"Missing imputed dataset: {imputed_path}"
        )

    imputed = pd.read_parquet(imputed_path)

    assert imputed["match_id"].equals(
        test_masked["match_id"]
    )

    for col in numeric_cols:

        masked_positions = test_mask[col].astype(bool)

        if masked_positions.sum() == 0:
            continue

        actual = original_test.loc[
            masked_positions, col
        ].astype(float)

        predicted = imputed.loc[
            masked_positions, col
        ].astype(float)

        mae = np.mean(np.abs(actual - predicted))

        rmse = np.sqrt(
            np.mean((actual - predicted) ** 2)
        )

        feature_range = (
            original_test[col].max()
            - original_test[col].min()
        )

        if feature_range > 0:
            nmae = mae / feature_range
        else:
            nmae = np.nan

        all_numeric_results.append({
            "method": method.upper(),
            "feature": col,
            "masked_cells": int(masked_positions.sum()),
            "MAE": mae,
            "RMSE": rmse,
            "NMAE": nmae,
            "NMAE_percent": nmae * 100
        })


numeric_results = pd.DataFrame(all_numeric_results)

numeric_results.to_csv(
    OUTPUT_DIR / "numeric_feature_comparison.csv",
    index=False
)


# ==================================================
# 5. OVERALL NUMERIC COMPARISON
# ==================================================

overall_numeric = (
    numeric_results
    .groupby("method")
    .agg(
        mean_MAE=("MAE", "mean"),
        mean_RMSE=("RMSE", "mean"),
        mean_NMAE=("NMAE", "mean"),
        mean_NMAE_percent=("NMAE_percent", "mean")
    )
    .reset_index()
)

overall_numeric.to_csv(
    OUTPUT_DIR / "overall_numeric_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("OVERALL NUMERIC COMPARISON")
print("=" * 70)

print(overall_numeric.to_string(index=False))


# ==================================================
# 6. CATEGORICAL EVALUATION
# ==================================================

categorical_results = []

for method in METHODS:

    imputed = pd.read_parquet(
        RESULT_DIR / f"{method}_test.parquet"
    )

    for col in categorical_cols:

        masked_positions = test_mask[col].astype(bool)

        if masked_positions.sum() == 0:
            continue

        actual = original_test.loc[
            masked_positions, col
        ].astype(str)

        predicted = imputed.loc[
            masked_positions, col
        ].astype(str)

        accuracy = (actual == predicted).mean()

        categorical_results.append({
            "method": method.upper(),
            "feature": col,
            "masked_cells": int(masked_positions.sum()),
            "accuracy": accuracy
        })


categorical_results = pd.DataFrame(categorical_results)

categorical_results.to_csv(
    OUTPUT_DIR / "categorical_feature_comparison.csv",
    index=False
)

overall_categorical = (
    categorical_results
    .groupby("method")
    .agg(
        mean_categorical_accuracy=("accuracy", "mean")
    )
    .reset_index()
)

overall_categorical.to_csv(
    OUTPUT_DIR / "overall_categorical_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("OVERALL CATEGORICAL COMPARISON")
print("=" * 70)

print(overall_categorical.to_string(index=False))


# ==================================================
# 7. MICE CONVERGENCE DIAGNOSTIC
# ==================================================

print("\n" + "=" * 70)
print("MICE CONVERGENCE DIAGNOSTIC")
print("=" * 70)

train_numeric = train_masked[numeric_cols].copy()

# Use a reproducible training sample for the diagnostic
sample_size = min(
    MICE_SAMPLE_SIZE,
    len(train_numeric)
)

mice_sample = train_numeric.sample(
    n=sample_size,
    random_state=RANDOM_STATE
)

print("MICE diagnostic sample:", len(mice_sample))
print("Maximum iterations:", MICE_MAX_ITER)
print("Tolerance:", MICE_TOL)

scaler = StandardScaler()

sample_scaled = scaler.fit_transform(mice_sample)

mice = IterativeImputer(
    max_iter=MICE_MAX_ITER,
    tol=MICE_TOL,
    random_state=RANDOM_STATE,
    initial_strategy="mean",
    verbose=0
)

with warnings.catch_warnings(record=True) as caught_warnings:

    warnings.simplefilter("always")

    mice.fit(sample_scaled)

convergence_warnings = [
    str(w.message)
    for w in caught_warnings
    if "ConvergenceWarning" in w.category.__name__
]

iterations_used = mice.n_iter_

if convergence_warnings:
    convergence_status = "NOT CONVERGED"
else:
    convergence_status = "CONVERGED"

print("\nMICE convergence status:", convergence_status)
print("Iterations used:", iterations_used)

if convergence_warnings:
    for warning_message in convergence_warnings:
        print("Warning:", warning_message)

mice_diagnostic = pd.DataFrame([{
    "sample_size": sample_size,
    "max_iter": MICE_MAX_ITER,
    "tolerance": MICE_TOL,
    "iterations_used": iterations_used,
    "convergence_status": convergence_status,
    "convergence_warning_count": len(convergence_warnings)
}])

mice_diagnostic.to_csv(
    OUTPUT_DIR / "mice_convergence_diagnostic.csv",
    index=False
)


# ==================================================
# 8. PLOT 1 - NMAE COMPARISON
# ==================================================

pivot_nmae = numeric_results.pivot(
    index="feature",
    columns="method",
    values="NMAE_percent"
)

ax = pivot_nmae.plot(
    kind="bar",
    figsize=(15, 7)
)

ax.set_title("NMAE Comparison by Feature - Bet365")
ax.set_xlabel("Features")
ax.set_ylabel("NMAE (%)")
ax.legend(title="Imputation Method")

plt.xticks(rotation=65, ha="right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "nmae_feature_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# 9. PLOT 2 - OVERALL MAE AND RMSE
# ==================================================

plot_data = overall_numeric.set_index("method")[
    ["mean_MAE", "mean_RMSE"]
]

ax = plot_data.plot(
    kind="bar",
    figsize=(9, 6)
)

ax.set_title("Overall MAE and RMSE - Bet365")
ax.set_xlabel("Imputation Method")
ax.set_ylabel("Error")
ax.legend(["Mean MAE", "Mean RMSE"])

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "overall_error_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# 10. PLOT 3 - CATEGORICAL ACCURACY
# ==================================================

categorical_plot = overall_categorical.set_index("method")

ax = categorical_plot.plot(
    kind="bar",
    figsize=(8, 5),
    legend=False
)

ax.set_title("Categorical Imputation Accuracy - Bet365")
ax.set_xlabel("Imputation Method")
ax.set_ylabel("Mean Accuracy")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "categorical_accuracy_comparison.png",
    dpi=300
)

plt.close()


# ==================================================
# 11. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 70)
print("STEP 6.1 COMPLETED")
print("=" * 70)

print("\nNumeric comparison:")
print(overall_numeric.to_string(index=False))

print("\nCategorical comparison:")
print(overall_categorical.to_string(index=False))

print("\nMICE convergence:")
print(mice_diagnostic.to_string(index=False))

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for file in sorted(OUTPUT_DIR.iterdir()):
    print("-", file.name)

print("\nEvaluation completed successfully.")
