
import numpy as np
import pandas as pd
from pathlib import Path
from phase3_data_integrity import assign_masked_values, count_masked_changes, restore_unmasked_features

# ============================================================
# STEP 6.3 - IMPUTATION CONSISTENCY CORRECTION
# Bookmaker: Bet365
# ============================================================

BASE_DIR = Path("data")

SPLIT_DIR = BASE_DIR / "train_test_split"
ORIGINAL_DIR = BASE_DIR / "model_a_categorical"
IMPUTATION_DIR = BASE_DIR / "imputation_results" / "bet365"

OUTPUT_DIR = BASE_DIR / "imputation_consistency_verified_v2" / "bet365"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ["mean", "knn", "iterative"]
OUTCOMES = ["home", "draw", "away"]

ODDS_BINS = [0, 1.5, 2, 3, 5, 10, float("inf")]
ODDS_LABELS = [
    "Very_Low",
    "Low",
    "Medium",
    "High",
    "Very_High",
    "Extreme"
]

# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 70)
print("STEP 6.3 - IMPUTATION CONSISTENCY CORRECTION")
print("=" * 70)

masked_test = pd.read_parquet(
    SPLIT_DIR / "bet365_test.parquet"
)

test_mask = pd.read_parquet(
    SPLIT_DIR / "bet365_test_mask.parquet"
)

original = pd.read_parquet(
    ORIGINAL_DIR / "bet365_features.parquet"
)

assert len(masked_test) == len(test_mask), (
    "Mask and test dataset row counts do not match."
)

assert masked_test["match_id"].is_unique
assert original["match_id"].is_unique

# Align original data using match_id
original_indexed = original.set_index("match_id")

original_test = (
    original_indexed
    .loc[masked_test["match_id"]]
    .reset_index()
)

assert original_test["match_id"].equals(
    masked_test["match_id"]
)

print("Test rows:", len(masked_test))
print("Mask rows:", len(test_mask))
print("Original test rows:", len(original_test))
print("Alignment verified.")

# ============================================================
# 2. FEATURE DEFINITIONS
# ============================================================

numeric_base_features = []

for outcome in OUTCOMES:
    numeric_base_features.extend([
        f"{outcome}_open",
        f"{outcome}_last",
        f"{outcome}_mean",
        f"{outcome}_std",
        f"{outcome}_min",
        f"{outcome}_max"
    ])

numeric_base_features.append("odds_record_count")

derived_numeric_features = []

for outcome in OUTCOMES:
    derived_numeric_features.extend([
        f"{outcome}_change",
        f"{outcome}_change_pct"
    ])

derived_categorical_features = [
    "opening_favorite",
    "last_favorite",
    "favorite_changed",
    "home_movement_direction",
    "draw_movement_direction",
    "away_movement_direction",
    "home_open_odds_band",
    "draw_open_odds_band",
    "away_open_odds_band",
    "opening_favorite_odds_band",
    "last_favorite_odds_band"
]

# Convert mask columns to Boolean.
# The mask is aligned by row order.
for col in test_mask.columns:
    test_mask[col] = test_mask[col].fillna(False).astype(bool)

# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def masked_positions(mask_df, column, row_count):
    """
    Returns the positions artificially masked for a feature.
    """

    if column not in mask_df.columns:
        return np.zeros(row_count, dtype=bool)

    return mask_df[column].to_numpy(dtype=bool)


def correct_masked_values(
    df,
    mask_df,
    column,
    correction_function
):
    """
    Applies a correction only to artificially imputed cells.
    Observed values remain unchanged.
    """

    if column not in df.columns:
        return

    positions = masked_positions(
        mask_df,
        column,
        len(df)
    )

    if not positions.any():
        return

    values = pd.to_numeric(
        df.loc[positions, column],
        errors="coerce"
    )

    df.loc[positions, column] = correction_function(
        values
    )


def movement_direction(value):

    if pd.isna(value):
        return np.nan

    if value > 1:
        return "Increased"

    elif value < -1:
        return "Decreased"

    return "Stable"


def calculate_odds_band(values):

    return pd.cut(
        values,
        bins=ODDS_BINS,
        labels=ODDS_LABELS,
        include_lowest=True
    )


def calculate_favorite(df, columns, suffix):

    favorite = (
        df[columns]
        .idxmin(axis=1)
        .str.replace(suffix, "", regex=False)
        .str.title()
    )

    return favorite


# ============================================================
# 4. CORRECT BASE NUMERIC FEATURES
# ============================================================

def correct_base_numeric_features(df, mask_df):

    # Standard deviations cannot be negative.
    for outcome in OUTCOMES:

        col = f"{outcome}_std"

        correct_masked_values(
            df,
            mask_df,
            col,
            lambda x: x.clip(lower=0)
        )

    # Odds must be strictly positive.
    odds_columns = []

    for outcome in OUTCOMES:

        odds_columns.extend([
            f"{outcome}_open",
            f"{outcome}_last",
            f"{outcome}_mean",
            f"{outcome}_min",
            f"{outcome}_max"
        ])

    for col in odds_columns:

        correct_masked_values(
            df,
            mask_df,
            col,
            lambda x: x.clip(lower=0.000001)
        )

    # Odds record count must be a positive integer.
    correct_masked_values(
        df,
        mask_df,
        "odds_record_count",
        lambda x: x.round().clip(lower=1)
    )

    return df


# ============================================================
# 5. RECONSTRUCT DERIVED NUMERIC FEATURES
# ============================================================

def reconstruct_numeric_features(df, mask_df):

    for outcome in OUTCOMES:

        open_col = f"{outcome}_open"
        last_col = f"{outcome}_last"

        change_col = f"{outcome}_change"
        change_pct_col = f"{outcome}_change_pct"

        new_change = df[last_col] - df[open_col]
        new_change_pct = (new_change / df[open_col]) * 100
        assign_masked_values(df, mask_df, change_col, new_change)
        assign_masked_values(df, mask_df, change_pct_col, new_change_pct)

    return df


# ============================================================
# 6. RECONSTRUCT DERIVED CATEGORICAL FEATURES
# ============================================================

def reconstruct_categorical_features(df, mask_df):

    opening_columns = [
        f"{outcome}_open"
        for outcome in OUTCOMES
    ]

    last_columns = [
        f"{outcome}_last"
        for outcome in OUTCOMES
    ]

    # Opening favorite
    opening_favorite = calculate_favorite(
        df,
        opening_columns,
        "_open"
    )
    assign_masked_values(df, mask_df, "opening_favorite", opening_favorite)

    # Last favorite
    last_favorite = calculate_favorite(
        df,
        last_columns,
        "_last"
    )
    assign_masked_values(df, mask_df, "last_favorite", last_favorite)

    # Favorite changed?
    favorite_changed = np.where(
        df["opening_favorite"] != df["last_favorite"],
        "Yes",
        "No"
    )
    assign_masked_values(df, mask_df, "favorite_changed", favorite_changed)

    # Movement directions
    for outcome in OUTCOMES:

        change_pct_col = f"{outcome}_change_pct"

        col = f"{outcome}_movement_direction"
        assign_masked_values(
            df, mask_df, col, df[change_pct_col].apply(movement_direction)
        )

    # Opening odds bands
    for outcome in OUTCOMES:

        col = f"{outcome}_open_odds_band"
        assign_masked_values(
            df, mask_df, col, calculate_odds_band(df[f"{outcome}_open"])
        )

    # Favorite odds bands
    opening_favorite_odds = df[
        opening_columns
    ].min(axis=1)

    last_favorite_odds = df[
        last_columns
    ].min(axis=1)

    assign_masked_values(
        df, mask_df, "opening_favorite_odds_band",
        calculate_odds_band(opening_favorite_odds)
    )
    assign_masked_values(
        df, mask_df, "last_favorite_odds_band",
        calculate_odds_band(last_favorite_odds)
    )

    return df


# ============================================================
# 7. VALIDATION
# ============================================================

def validate_dataset(df):

    checks = []

    def add_check(name, condition):

        failed = int((~condition).sum())
        total = len(condition)

        checks.append({
            "check": name,
            "passed": total - failed,
            "failed": failed,
            "pass_rate_pct": (
                (total - failed) / total * 100
                if total > 0 else np.nan
            )
        })

    # No remaining missing values in predictors
    predictor_columns = (
        numeric_base_features
        + derived_numeric_features
        + derived_categorical_features
    )

    available_columns = [
        col for col in predictor_columns
        if col in df.columns
    ]

    missing_count = int(
        df[available_columns].isna().sum().sum()
    )

    checks.append({
        "check": "No remaining missing predictor values",
        "passed": (
            len(df) * len(available_columns)
            - missing_count
        ),
        "failed": missing_count,
        "pass_rate_pct": (
            100 * (
                1 - missing_count /
                (len(df) * len(available_columns))
            )
            if available_columns else np.nan
        )
    })

    # Positive odds
    for outcome in OUTCOMES:

        for suffix in [
            "open", "last", "mean", "min", "max"
        ]:

            col = f"{outcome}_{suffix}"

            add_check(
                f"{col} > 0",
                df[col] > 0
            )

    # Non-negative standard deviation
    for outcome in OUTCOMES:

        col = f"{outcome}_std"

        add_check(
            f"{col} >= 0",
            df[col] >= 0
        )

    # Positive integer odds record count
    add_check(
        "odds_record_count is positive integer",
        (
            (df["odds_record_count"] >= 1)
            & (
                df["odds_record_count"]
                == df["odds_record_count"].round()
            )
        )
    )

    # Min <= Mean <= Max
    for outcome in OUTCOMES:

        add_check(
            f"{outcome}: min <= mean",
            df[f"{outcome}_min"]
            <= df[f"{outcome}_mean"]
        )

        add_check(
            f"{outcome}: mean <= max",
            df[f"{outcome}_mean"]
            <= df[f"{outcome}_max"]
        )

    # Change consistency
    for outcome in OUTCOMES:

        expected_change = (
            df[f"{outcome}_last"]
            - df[f"{outcome}_open"]
        )

        add_check(
            f"{outcome}_change consistency",
            np.isclose(
                df[f"{outcome}_change"],
                expected_change,
                rtol=1e-6,
                atol=1e-8
            )
        )

    # Change percentage consistency
    for outcome in OUTCOMES:

        expected_pct = (
            (
                df[f"{outcome}_last"]
                - df[f"{outcome}_open"]
            )
            / df[f"{outcome}_open"]
        ) * 100

        add_check(
            f"{outcome}_change_pct consistency",
            np.isclose(
                df[f"{outcome}_change_pct"],
                expected_pct,
                rtol=1e-6,
                atol=1e-8
            )
        )

    # Favorite consistency
    expected_opening_favorite = calculate_favorite(
        df,
        [f"{x}_open" for x in OUTCOMES],
        "_open"
    )

    expected_last_favorite = calculate_favorite(
        df,
        [f"{x}_last" for x in OUTCOMES],
        "_last"
    )

    add_check(
        "Opening favorite consistency",
        df["opening_favorite"].astype(str)
        == expected_opening_favorite.astype(str)
    )

    add_check(
        "Last favorite consistency",
        df["last_favorite"].astype(str)
        == expected_last_favorite.astype(str)
    )

    add_check(
        "Favorite changed consistency",
        df["favorite_changed"].astype(str)
        == np.where(
            expected_opening_favorite
            != expected_last_favorite,
            "Yes",
            "No"
        )
    )

    return pd.DataFrame(checks)


# ============================================================
# 8. EVALUATE RECONSTRUCTED FEATURES
# ============================================================

def evaluate_reconstructed_features(
    original_df,
    corrected_df,
    mask_df
):

    numeric_results = []
    categorical_results = []

    # Numeric derived features
    for col in derived_numeric_features:

        if col not in mask_df.columns:
            continue

        positions = masked_positions(
            mask_df,
            col,
            len(corrected_df)
        )

        if not positions.any():
            continue

        actual = original_df.loc[
            positions, col
        ].astype(float)

        predicted = corrected_df.loc[
            positions, col
        ].astype(float)

        mae = np.mean(
            np.abs(actual - predicted)
        )

        rmse = np.sqrt(
            np.mean((actual - predicted) ** 2)
        )

        numeric_results.append({
            "feature": col,
            "masked_cells": int(positions.sum()),
            "MAE": mae,
            "RMSE": rmse
        })

    # Categorical derived features
    for col in derived_categorical_features:

        if col not in mask_df.columns:
            continue

        positions = masked_positions(
            mask_df,
            col,
            len(corrected_df)
        )

        if not positions.any():
            continue

        actual = (
            original_df.loc[positions, col]
            .astype(str)
        )

        predicted = (
            corrected_df.loc[positions, col]
            .astype(str)
        )

        accuracy = (
            actual == predicted
        ).mean()

        categorical_results.append({
            "feature": col,
            "masked_cells": int(positions.sum()),
            "Accuracy": accuracy
        })

    return (
        pd.DataFrame(numeric_results),
        pd.DataFrame(categorical_results)
    )


# ============================================================
# 9. RUN ALL METHODS
# ============================================================

summary = []

for method in METHODS:

    print("\n" + "=" * 70)
    print("METHOD:", method.upper())
    print("=" * 70)

    input_file = (
        IMPUTATION_DIR / f"{method}_test.parquet"
    )

    if not input_file.exists():
        raise FileNotFoundError(
            f"Missing imputation result: {input_file}"
        )

    df = pd.read_parquet(input_file)

    assert df["match_id"].equals(
        masked_test["match_id"]
    ), f"{method}: match_id alignment error."

    # Preserve original imputation output
    corrected = df.copy()

    # Step A: Correct base numeric values
    corrected = correct_base_numeric_features(
        corrected,
        test_mask
    )

    # Step B: Reconstruct dependent numeric features
    corrected = reconstruct_numeric_features(
        corrected,
        test_mask
    )

    # Step C: Reconstruct dependent categorical features
    corrected = reconstruct_categorical_features(
        corrected,
        test_mask
    )

    # Enforce the same all-feature preservation rule used for train data.
    before_observed_restore = corrected.copy()
    corrected = restore_unmasked_features(
        corrected, original_test, test_mask
    )
    masked_restore_changes = count_masked_changes(
        before_observed_restore, corrected, test_mask
    )
    if masked_restore_changes != 0:
        raise ValueError(
            f"{method}: observed-value restoration changed "
            f"{masked_restore_changes} imputed cells."
        )

    # Step D: Validate
    validation = validate_dataset(corrected)

    # Step E: Evaluate reconstructed masked features
    numeric_eval, categorical_eval = (
        evaluate_reconstructed_features(
            original_test,
            corrected,
            test_mask
        )
    )

    # Save corrected dataset
    output_file = (
        OUTPUT_DIR / f"{method}_test_corrected.parquet"
    )

    corrected.to_parquet(
        output_file,
        index=False
    )

    validation.to_csv(
        OUTPUT_DIR / f"{method}_validation.csv",
        index=False
    )

    numeric_eval.to_csv(
        OUTPUT_DIR / f"{method}_derived_numeric_evaluation.csv",
        index=False
    )

    categorical_eval.to_csv(
        OUTPUT_DIR / f"{method}_derived_categorical_evaluation.csv",
        index=False
    )

    failed_checks = int(
        validation["failed"].sum()
    )

    total_checks = int(
        validation["passed"].sum()
        + validation["failed"].sum()
    )

    pass_rate = (
        validation["passed"].sum()
        / total_checks * 100
        if total_checks > 0 else np.nan
    )

    summary.append({
        "method": method.upper(),
        "failed_validation_rows": failed_checks,
        "total_validation_rows": total_checks,
        "aggregate_pass_rate_pct": pass_rate,
        "numeric_derived_features_evaluated": len(numeric_eval),
        "categorical_derived_features_evaluated": len(categorical_eval),
        "masked_values_changed_during_restore": masked_restore_changes
    })

    print("\nValidation results:")
    print(validation.to_string(index=False))

    print("\nNumeric derived feature evaluation:")
    print(
        numeric_eval.to_string(index=False)
        if not numeric_eval.empty
        else "No masked numeric derived features."
    )

    print("\nCategorical derived feature evaluation:")
    print(
        categorical_eval.to_string(index=False)
        if not categorical_eval.empty
        else "No masked categorical derived features."
    )

    print("\nSaved:", output_file)

# ============================================================
# 10. FINAL SUMMARY
# ============================================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "consistency_correction_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("STEP 6.3 COMPLETED")
print("=" * 70)

print(summary_df.to_string(index=False))

print("\nOutput directory:", OUTPUT_DIR)
