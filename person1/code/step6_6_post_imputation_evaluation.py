import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# STEP 6.6 - POST-IMPUTATION EVALUATION
# Bet365
# Before correction vs After correction
# ============================================================

BASE = Path("data")

SPLIT_DIR = BASE / "train_test_split"
ORIGINAL_DIR = BASE / "model_a_categorical"

BEFORE_DIR = BASE / "imputation_consistency" / "bet365"
AFTER_DIR = BASE / "imputation_final" / "bet365"

OUTPUT_DIR = BASE / "imputation_post_evaluation" / "bet365"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ["mean", "knn", "iterative"]

TOL = 1e-9

print("=" * 75)
print("STEP 6.6 - POST-IMPUTATION EVALUATION")
print("Before Correction vs After Correction")
print("=" * 75)


# ============================================================
# 1. LOAD DATA
# ============================================================

masked_test = pd.read_parquet(
    SPLIT_DIR / "bet365_test.parquet"
)

mask = pd.read_parquet(
    SPLIT_DIR / "bet365_test_mask.parquet"
)

original = pd.read_parquet(
    ORIGINAL_DIR / "bet365_features.parquet"
)

if len(masked_test) != len(mask):
    raise ValueError("Test data and mask row counts do not match.")

if not masked_test["match_id"].is_unique:
    raise ValueError("Duplicate match_id in test data.")

if not original["match_id"].is_unique:
    raise ValueError("Duplicate match_id in original data.")

# Align original test data using match_id.
original_test = (
    original.set_index("match_id")
    .loc[masked_test["match_id"]]
    .reset_index()
)

if not original_test["match_id"].equals(
    masked_test["match_id"]
):
    raise ValueError("Original data alignment failed.")

# Mask file has no match_id.
# Therefore, row-order alignment is required.
for col in mask.columns:
    mask[col] = (
        mask[col]
        .fillna(False)
        .astype(bool)
    )

print(f"Test rows: {len(masked_test):,}")
print(f"Mask rows: {len(mask):,}")
print("Original data aligned by match_id.")
print("Mask aligned by preserved row order.")


# ============================================================
# 2. IDENTIFY NUMERIC AND CATEGORICAL FEATURES
# ============================================================

features = [
    col for col in mask.columns
    if col in original_test.columns
]

numeric_features = [
    col for col in features
    if pd.api.types.is_numeric_dtype(
        original_test[col]
    )
]

categorical_features = [
    col for col in features
    if col not in numeric_features
]

print("\nFEATURE INFORMATION")
print("-" * 75)
print(f"Total predictor features: {len(features)}")
print(f"Numeric features: {len(numeric_features)}")
print(f"Categorical features: {len(categorical_features)}")

if len(numeric_features) + len(categorical_features) != len(features):
    raise ValueError("Feature classification mismatch.")


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def get_mask(feature):

    return mask[feature].to_numpy(dtype=bool)


def calculate_numeric_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid = (
        np.isfinite(actual)
        & np.isfinite(predicted)
    )

    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        return {
            "count": 0,
            "mae": np.nan,
            "rmse": np.nan
        }

    errors = actual - predicted

    mae = np.mean(np.abs(errors))

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    return {
        "count": len(actual),
        "mae": mae,
        "rmse": rmse
    }


def calculate_accuracy(actual, predicted):

    actual = np.asarray(actual, dtype=object)
    predicted = np.asarray(predicted, dtype=object)

    valid = (
        pd.notna(actual)
        & pd.notna(predicted)
    )

    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        return np.nan

    return np.mean(actual == predicted)


# ============================================================
# 4. NUMERIC FEATURE EVALUATION
# ============================================================

numeric_results = []

overall_numeric_results = []

for method in METHODS:

    print("\n" + "=" * 75)
    print(f"NUMERIC EVALUATION: {method.upper()}")
    print("=" * 75)

    before_path = (
        BEFORE_DIR
        / f"{method}_test_corrected.parquet"
    )

    after_path = (
        AFTER_DIR
        / f"{method}_test_final.parquet"
    )

    if not before_path.exists():
        raise FileNotFoundError(before_path)

    if not after_path.exists():
        raise FileNotFoundError(after_path)

    before_df = pd.read_parquet(before_path)
    after_df = pd.read_parquet(after_path)

    for name, df in [
        ("Before", before_df),
        ("After", after_df)
    ]:

        if not df["match_id"].equals(
            masked_test["match_id"]
        ):
            raise ValueError(
                f"{method}: {name} match_id alignment error."
            )

    method_results = []

    for feature in numeric_features:

        feature_mask = get_mask(feature)

        positions = np.flatnonzero(feature_mask)

        if len(positions) == 0:
            continue

        actual = (
            original_test[feature]
            .iloc[positions]
            .to_numpy(dtype=float)
        )

        before_values = (
            before_df[feature]
            .iloc[positions]
            .to_numpy(dtype=float)
        )

        after_values = (
            after_df[feature]
            .iloc[positions]
            .to_numpy(dtype=float)
        )

        before_metrics = calculate_numeric_metrics(
            actual,
            before_values
        )

        after_metrics = calculate_numeric_metrics(
            actual,
            after_values
        )

        feature_range = (
            original_test[feature].max()
            - original_test[feature].min()
        )

        if pd.notna(feature_range) and feature_range > 0:

            before_nmae = (
                before_metrics["mae"] / feature_range
            )

            after_nmae = (
                after_metrics["mae"] / feature_range
            )

        else:

            before_nmae = np.nan
            after_nmae = np.nan

        if before_metrics["mae"] > 0:

            improvement_pct = (
                (
                    before_metrics["mae"]
                    - after_metrics["mae"]
                )
                / before_metrics["mae"]
            ) * 100

        else:

            improvement_pct = np.nan

        changed_count = int(
            np.sum(
                ~np.isclose(
                    before_values,
                    after_values,
                    rtol=0,
                    atol=TOL
                )
            )
        )

        row = {

            "method": method.upper(),

            "feature": feature,

            "masked_cells": len(positions),

            "changed_cells_after_correction": changed_count,

            "before_mae": before_metrics["mae"],

            "after_mae": after_metrics["mae"],

            "before_rmse": before_metrics["rmse"],

            "after_rmse": after_metrics["rmse"],

            "before_nmae": before_nmae,

            "after_nmae": after_nmae,

            "mae_improvement_pct": improvement_pct

        }

        numeric_results.append(row)

        method_results.append(row)

    method_df = pd.DataFrame(method_results)

    if len(method_df) == 0:
        raise ValueError(
            f"No masked numeric features found for {method}."
        )

    # Macro average across features.
    overall_numeric_results.append({

        "method": method.upper(),

        "numeric_features_evaluated": len(method_df),

        "total_masked_cells": int(
            method_df["masked_cells"].sum()
        ),

        "changed_cells_after_correction": int(
            method_df["changed_cells_after_correction"].sum()
        ),

        "before_macro_mae": method_df["before_mae"].mean(),

        "after_macro_mae": method_df["after_mae"].mean(),

        "before_macro_rmse": method_df["before_rmse"].mean(),

        "after_macro_rmse": method_df["after_rmse"].mean(),

        "before_macro_nmae": method_df["before_nmae"].mean(),

        "after_macro_nmae": method_df["after_nmae"].mean(),

        "mae_improvement_pct": (
            (
                method_df["before_mae"].mean()
                - method_df["after_mae"].mean()
            )
            / method_df["before_mae"].mean()
            * 100
            if method_df["before_mae"].mean() > 0
            else np.nan
        )

    })


# ============================================================
# 5. CATEGORICAL FEATURE EVALUATION
# ============================================================

categorical_results = []

overall_categorical_results = []

for method in METHODS:

    print("\n" + "=" * 75)
    print(f"CATEGORICAL EVALUATION: {method.upper()}")
    print("=" * 75)

    before_df = pd.read_parquet(
        BEFORE_DIR / f"{method}_test_corrected.parquet"
    )

    after_df = pd.read_parquet(
        AFTER_DIR / f"{method}_test_final.parquet"
    )

    method_results = []

    for feature in categorical_features:

        feature_mask = get_mask(feature)

        positions = np.flatnonzero(feature_mask)

        if len(positions) == 0:
            continue

        actual = (
            original_test[feature]
            .iloc[positions]
            .astype(object)
            .to_numpy()
        )

        before_values = (
            before_df[feature]
            .iloc[positions]
            .astype(object)
            .to_numpy()
        )

        after_values = (
            after_df[feature]
            .iloc[positions]
            .astype(object)
            .to_numpy()
        )

        before_accuracy = calculate_accuracy(
            actual,
            before_values
        )

        after_accuracy = calculate_accuracy(
            actual,
            after_values
        )

        changed_count = int(
            np.sum(before_values != after_values)
        )

        row = {

            "method": method.upper(),

            "feature": feature,

            "masked_cells": len(positions),

            "changed_cells_after_correction": changed_count,

            "before_accuracy": before_accuracy,

            "after_accuracy": after_accuracy,

            "accuracy_difference": (
                after_accuracy - before_accuracy
            )

        }

        categorical_results.append(row)

        method_results.append(row)

    method_df = pd.DataFrame(method_results)

    if len(method_df) > 0:

        overall_categorical_results.append({

            "method": method.upper(),

            "categorical_features_evaluated": len(method_df),

            "total_masked_cells": int(
                method_df["masked_cells"].sum()
            ),

            "changed_cells_after_correction": int(
                method_df["changed_cells_after_correction"].sum()
            ),

            "before_macro_accuracy": (
                method_df["before_accuracy"].mean()
            ),

            "after_macro_accuracy": (
                method_df["after_accuracy"].mean()
            )

        })


# ============================================================
# 6. CREATE DATAFRAMES
# ============================================================

numeric_df = pd.DataFrame(numeric_results)

overall_numeric_df = pd.DataFrame(
    overall_numeric_results
)

categorical_df = pd.DataFrame(
    categorical_results
)

overall_categorical_df = pd.DataFrame(
    overall_categorical_results
)


# ============================================================
# 7. SAVE CSV RESULTS
# ============================================================

numeric_df.to_csv(
    OUTPUT_DIR / "numeric_before_after_comparison.csv",
    index=False
)

overall_numeric_df.to_csv(
    OUTPUT_DIR / "overall_numeric_comparison.csv",
    index=False
)

categorical_df.to_csv(
    OUTPUT_DIR / "categorical_before_after_comparison.csv",
    index=False
)

overall_categorical_df.to_csv(
    OUTPUT_DIR / "overall_categorical_comparison.csv",
    index=False
)


# ============================================================
# 8. PRINT NUMERIC RESULTS
# ============================================================

print("\n" + "=" * 75)
print("OVERALL NUMERIC COMPARISON")
print("=" * 75)

print(
    overall_numeric_df.to_string(index=False)
)


# ============================================================
# 9. PRINT CATEGORICAL RESULTS
# ============================================================

print("\n" + "=" * 75)
print("OVERALL CATEGORICAL COMPARISON")
print("=" * 75)

if len(overall_categorical_df) > 0:

    print(
        overall_categorical_df.to_string(index=False)
    )

else:

    print("No categorical features were evaluated.")


# ============================================================
# 10. FINAL INTERPRETATION
# ============================================================

print("\n" + "=" * 75)
print("STEP 6.6 COMPLETED")
print("=" * 75)

print("\nSaved files:")

print("1. numeric_before_after_comparison.csv")

print("2. overall_numeric_comparison.csv")

print("3. categorical_before_after_comparison.csv")

print("4. overall_categorical_comparison.csv")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nEvaluation uses only artificially masked test cells.")
print("Original values are used as ground truth.")
print("Macro metrics are calculated across features.")