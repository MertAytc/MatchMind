
import numpy as np
import pandas as pd

from pathlib import Path
from phase3_data_integrity import restore_unmasked_features

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer


# ==================================================
# 1. PATHS
# ==================================================

SPLIT_DIR = Path("data/train_test_split")
ORIGINAL_DIR = Path("data/model_a_categorical")

OUTPUT_DIR = Path("data/imputation_results/bet365")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD DATA
# ==================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

train_masked = pd.read_parquet(
    SPLIT_DIR / "bet365_train.parquet"
)

test_masked = pd.read_parquet(
    SPLIT_DIR / "bet365_test.parquet"
)

train_mask = pd.read_parquet(
    SPLIT_DIR / "bet365_train_mask.parquet"
)

test_mask = pd.read_parquet(
    SPLIT_DIR / "bet365_test_mask.parquet"
)

original = pd.read_parquet(
    ORIGINAL_DIR / "bet365_features.parquet"
)

print("Train rows:", len(train_masked))
print("Test rows:", len(test_masked))
print("Original rows:", len(original))


# ==================================================
# 3. ALIGN ORIGINAL DATA USING MATCH_ID
# ==================================================

print("\n" + "=" * 70)
print("VERIFYING DATA ALIGNMENT")
print("=" * 70)

assert original["match_id"].is_unique, (
    "Duplicate match_id found in original dataset."
)

assert train_masked["match_id"].is_unique
assert test_masked["match_id"].is_unique

original_indexed = original.set_index("match_id")

original_train = (
    original_indexed
    .loc[train_masked["match_id"]]
    .reset_index()
)

original_test = (
    original_indexed
    .loc[test_masked["match_id"]]
    .reset_index()
)

assert original_train["match_id"].equals(
    train_masked["match_id"]
)

assert original_test["match_id"].equals(
    test_masked["match_id"]
)

# Verify mask row alignment
assert len(train_mask) == len(train_masked)
assert len(test_mask) == len(test_masked)

print("Data alignment verified successfully.")
print("Train alignment:", len(original_train))
print("Test alignment:", len(original_test))


# ==================================================
# 4. FEATURE SELECTION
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
    col for col in train_masked.columns
    if col not in EXCLUDED_COLUMNS
]

numeric_cols = [
    col for col in feature_cols
    if pd.api.types.is_numeric_dtype(train_masked[col])
]

categorical_cols = [
    col for col in feature_cols
    if col not in numeric_cols
]

print("\n" + "=" * 70)
print("FEATURE INFORMATION")
print("=" * 70)

print("Total features:", len(feature_cols))
print("Numeric features:", len(numeric_cols))
print("Categorical features:", len(categorical_cols))

print("\nNumeric columns:")
print(numeric_cols)

print("\nCategorical columns:")
print(categorical_cols)


# ==================================================
# 5. PREPARE DATA
# ==================================================

def prepare_data(df):

    numeric = df[numeric_cols].copy()

    categorical = df[categorical_cols].copy()

    for col in categorical_cols:
        categorical[col] = categorical[col].astype(object)

        categorical[col] = categorical[col].where(
            pd.notna(categorical[col]),
            np.nan
        )

    return numeric, categorical


X_train_num, X_train_cat = prepare_data(train_masked)
X_test_num, X_test_cat = prepare_data(test_masked)

original_train_num, original_train_cat = prepare_data(original_train)
original_test_num, original_test_cat = prepare_data(original_test)


# ==================================================
# 6. CATEGORICAL IMPUTATION
# ==================================================

def impute_categorical(train_cat, test_cat):

    imputer = SimpleImputer(
        strategy="most_frequent",
        keep_empty_features=True
    )

    train_result = imputer.fit_transform(train_cat)
    test_result = imputer.transform(test_cat)

    train_result = pd.DataFrame(
        train_result,
        columns=categorical_cols,
        index=train_cat.index
    )

    test_result = pd.DataFrame(
        test_result,
        columns=categorical_cols,
        index=test_cat.index
    )

    return train_result, test_result


# ==================================================
# 7. MEAN IMPUTATION
# ==================================================

def impute_mean(train_num, test_num):

    imputer = SimpleImputer(
        strategy="mean",
        keep_empty_features=True
    )

    train_result = imputer.fit_transform(train_num)
    test_result = imputer.transform(test_num)

    return (
        pd.DataFrame(
            train_result,
            columns=numeric_cols,
            index=train_num.index
        ),
        pd.DataFrame(
            test_result,
            columns=numeric_cols,
            index=test_num.index
        )
    )


# ==================================================
# 8. KNN IMPUTATION
# ==================================================

def impute_knn(train_num, test_num):

    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(train_num)
    test_scaled = scaler.transform(test_num)

    imputer = KNNImputer(
        n_neighbors=5,
        weights="distance",
        keep_empty_features=True
    )

    train_imputed = imputer.fit_transform(train_scaled)
    test_imputed = imputer.transform(test_scaled)

    train_result = scaler.inverse_transform(train_imputed)
    test_result = scaler.inverse_transform(test_imputed)

    return (
        pd.DataFrame(
            train_result,
            columns=numeric_cols,
            index=train_num.index
        ),
        pd.DataFrame(
            test_result,
            columns=numeric_cols,
            index=test_num.index
        )
    )


# ==================================================
# 9. ITERATIVE IMPUTATION (MICE)
# ==================================================

def impute_iterative(train_num, test_num):

    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(train_num)
    test_scaled = scaler.transform(test_num)

    imputer = IterativeImputer(
        max_iter=10,
        random_state=42,
        initial_strategy="mean"
    )

    train_imputed = imputer.fit_transform(train_scaled)
    test_imputed = imputer.transform(test_scaled)

    train_result = scaler.inverse_transform(train_imputed)
    test_result = scaler.inverse_transform(test_imputed)

    return (
        pd.DataFrame(
            train_result,
            columns=numeric_cols,
            index=train_num.index
        ),
        pd.DataFrame(
            test_result,
            columns=numeric_cols,
            index=test_num.index
        )
    )


# ==================================================
# 10. NUMERIC EVALUATION
# ==================================================

def evaluate_numeric(original_df, imputed_df, mask_df):

    results = []

    for col in numeric_cols:

        missing_positions = mask_df[col].astype(bool)

        if missing_positions.sum() == 0:
            continue

        actual = original_df.loc[
            missing_positions, col
        ].astype(float)

        predicted = imputed_df.loc[
            missing_positions, col
        ].astype(float)

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        results.append({
            "feature": col,
            "masked_cells": int(missing_positions.sum()),
            "MAE": mae,
            "RMSE": rmse
        })

    return pd.DataFrame(results)


# ==================================================
# 11. CATEGORICAL EVALUATION
# ==================================================

def evaluate_categorical(original_df, imputed_df, mask_df):

    results = []

    for col in categorical_cols:

        missing_positions = mask_df[col].astype(bool)

        if missing_positions.sum() == 0:
            continue

        actual = original_df.loc[
            missing_positions, col
        ].astype(str)

        predicted = imputed_df.loc[
            missing_positions, col
        ].astype(str)

        accuracy = (actual == predicted).mean()

        results.append({
            "feature": col,
            "masked_cells": int(missing_positions.sum()),
            "Accuracy": accuracy
        })

    return pd.DataFrame(results)


# ==================================================
# 12. RUN IMPUTATION EXPERIMENTS
# ==================================================

methods = {
    "Mean": impute_mean,
    "KNN": impute_knn,
    "Iterative": impute_iterative
}

summary = []

for method_name, imputation_function in methods.items():

    print("\n" + "=" * 70)
    print("METHOD:", method_name)
    print("=" * 70)

    # Numeric imputation
    train_num_imputed, test_num_imputed = (
        imputation_function(
            X_train_num,
            X_test_num
        )
    )

    # Categorical imputation
    train_cat_imputed, test_cat_imputed = (
        impute_categorical(
            X_train_cat,
            X_test_cat
        )
    )

    # Reconstruct datasets
    train_result = train_masked.copy()
    test_result = test_masked.copy()

    for col in numeric_cols:
        train_result[col] = train_num_imputed[col]
        test_result[col] = test_num_imputed[col]

    for col in categorical_cols:
        train_result[col] = train_cat_imputed[col]
        test_result[col] = test_cat_imputed[col]

    # Scaler inverse-transforms can introduce tiny round-trip changes in
    # observed cells. Restore every mask=False feature from its raw source.
    train_result = restore_unmasked_features(
        train_result, original_train, train_mask
    )
    test_result = restore_unmasked_features(
        test_result, original_test, test_mask
    )

    # Verify no remaining missing values
    train_remaining = int(
        train_result[feature_cols].isna().sum().sum()
    )

    test_remaining = int(
        test_result[feature_cols].isna().sum().sum()
    )

    # Save imputed datasets
    train_result.to_parquet(
        OUTPUT_DIR / f"{method_name.lower()}_train.parquet",
        index=False
    )

    test_result.to_parquet(
        OUTPUT_DIR / f"{method_name.lower()}_test.parquet",
        index=False
    )

    # Evaluate only artificially masked TEST values
    numeric_results = evaluate_numeric(
        original_test,
        test_result,
        test_mask
    )

    categorical_results = evaluate_categorical(
        original_test,
        test_result,
        test_mask
    )

    mean_mae = numeric_results["MAE"].mean()
    mean_rmse = numeric_results["RMSE"].mean()

    mean_cat_accuracy = (
        categorical_results["Accuracy"].mean()
        if not categorical_results.empty
        else np.nan
    )

    print("\nNUMERIC EVALUATION")
    print(numeric_results.to_string(index=False))

    print("\nCATEGORICAL EVALUATION")
    print(categorical_results.to_string(index=False))

    print("\nOVERALL RESULTS")
    print("Mean MAE:", mean_mae)
    print("Mean RMSE:", mean_rmse)
    print("Categorical Accuracy:", mean_cat_accuracy)

    print("\nRemaining missing values:")
    print("Train:", train_remaining)
    print("Test:", test_remaining)

    # Save detailed metrics
    numeric_results.to_csv(
        OUTPUT_DIR / f"{method_name.lower()}_numeric_metrics.csv",
        index=False
    )

    categorical_results.to_csv(
        OUTPUT_DIR / f"{method_name.lower()}_categorical_metrics.csv",
        index=False
    )

    summary.append({
        "method": method_name,
        "mean_MAE": mean_mae,
        "mean_RMSE": mean_rmse,
        "categorical_accuracy": mean_cat_accuracy,
        "remaining_train_missing": train_remaining,
        "remaining_test_missing": test_remaining
    })


# ==================================================
# 13. FINAL COMPARISON
# ==================================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "imputation_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL IMPUTATION COMPARISON - BET365")
print("=" * 70)

print(summary_df.to_string(index=False))

print("\nImputation experiment completed successfully.")
