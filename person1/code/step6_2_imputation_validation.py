
import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# STEP 6.2 - IMPUTATION VALIDATION
# ============================================================

SPLIT_DIR = Path("data/train_test_split")
RESULT_DIR = Path("data/imputation_results/bet365")
OUTPUT_DIR = Path("data/imputation_validation/bet365")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ["mean", "knn", "iterative"]

ODDS_BINS = [0, 1.5, 2, 3, 5, 10, np.inf]

ODDS_LABELS = [
    "Very_Low",
    "Low",
    "Medium",
    "High",
    "Very_High",
    "Extreme"
]

MOVEMENT_THRESHOLD = 1.0
NUMERIC_TOLERANCE = 1e-5


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_text(value):
    if pd.isna(value):
        return ""

    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "_")
    )


def expected_favorite(row, prefix):

    columns = [
        f"home_{prefix}",
        f"draw_{prefix}",
        f"away_{prefix}"
    ]

    values = [row[col] for col in columns]

    if any(pd.isna(v) for v in values):
        return np.nan

    index = int(np.argmin(values))

    return ["home", "draw", "away"][index]


def expected_movement(change_pct):

    if pd.isna(change_pct):
        return np.nan

    if change_pct > MOVEMENT_THRESHOLD:
        return "increased"

    if change_pct < -MOVEMENT_THRESHOLD:
        return "decreased"

    return "stable"


def expected_odds_band(value):

    if pd.isna(value):
        return np.nan

    result = pd.cut(
        pd.Series([value]),
        bins=ODDS_BINS,
        labels=ODDS_LABELS,
        right=True,
        include_lowest=True
    )

    return str(result.iloc[0])


def favorite_changed_value(value):

    value = normalize_text(value)

    changed_values = {
        "true", "yes", "1", "changed",
        "favorite_changed", "different"
    }

    unchanged_values = {
        "false", "no", "0", "unchanged",
        "not_changed", "same"
    }

    if value in changed_values:
        return True

    if value in unchanged_values:
        return False

    return None


def add_check(
    results,
    method,
    check_name,
    passed,
    total,
    details=""
):

    results.append({
        "method": method.upper(),
        "check": check_name,
        "passed": int(passed),
        "total": int(total),
        "failed": int(total - passed),
        "pass_rate": (
            passed / total * 100
            if total > 0 else np.nan
        ),
        "details": details
    })


# ============================================================
# 1. LOAD TEST DATA AND MASK
# ============================================================

print("=" * 70)
print("STEP 6.2 - IMPUTATION VALIDATION")
print("=" * 70)

test_masked = pd.read_parquet(
    SPLIT_DIR / "bet365_test.parquet"
)

test_mask = pd.read_parquet(
    SPLIT_DIR / "bet365_test_mask.parquet"
)

print("Test rows:", len(test_masked))
print("Mask rows:", len(test_mask))

# Mask does not contain match_id.
# Therefore, alignment is verified using row order and row count.

if len(test_masked) != len(test_mask):

    raise ValueError(
        "Test dataset and mask have different row counts!"
    )

print("Mask aligned by row order.")

# Verify that all mask columns exist in test data.

missing_mask_columns = [
    col for col in test_mask.columns
    if col not in test_masked.columns
]

if missing_mask_columns:

    raise ValueError(
        f"Mask columns missing in test data: "
        f"{missing_mask_columns}"
    )

print("Mask columns verified.")


# ============================================================
# 2. FEATURE DEFINITIONS
# ============================================================

numeric_columns = [
    "home_last", "home_mean", "home_std",
    "home_min", "home_max",

    "draw_last", "draw_mean", "draw_std",
    "draw_min", "draw_max",

    "away_last", "away_mean", "away_std",
    "away_min", "away_max",

    "odds_record_count",

    "home_open", "draw_open", "away_open",

    "home_change", "home_change_pct",
    "draw_change", "draw_change_pct",
    "away_change", "away_change_pct"
]

categorical_columns = [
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

all_features = numeric_columns + categorical_columns

for col in all_features:

    if col not in test_masked.columns:
        raise ValueError(
            f"Feature missing in test dataset: {col}"
        )

    if col not in test_mask.columns:
        raise ValueError(
            f"Feature missing in mask dataset: {col}"
        )

print("\nNumeric features:", len(numeric_columns))
print("Categorical features:", len(categorical_columns))
print("Total predictors:", len(all_features))


# ============================================================
# 3. VALIDATION
# ============================================================

all_checks = []
all_feature_checks = []
all_category_values = []

for method in METHODS:

    print("\n" + "=" * 70)
    print("VALIDATING:", method.upper())
    print("=" * 70)

    file_path = RESULT_DIR / f"{method}_test.parquet"

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    df = pd.read_parquet(file_path)

    # Verify row count and identity using match_id.
    if len(df) != len(test_masked):

        raise ValueError(
            f"{method}: row count mismatch!"
        )

    if not df["match_id"].equals(
        test_masked["match_id"]
    ):

        raise ValueError(
            f"{method}: match_id alignment error!"
        )

    print("Dataset alignment verified.")

    # --------------------------------------------------------
    # A. BASIC DATA QUALITY
    # --------------------------------------------------------

    missing_cells = int(
        df[all_features].isna().sum().sum()
    )

    add_check(
        all_checks,
        method,
        "Remaining missing values",
        1 if missing_cells == 0 else 0,
        1,
        f"Missing cells: {missing_cells}"
    )

    numeric_data = df[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    infinite_count = int(
        np.isinf(numeric_data.to_numpy()).sum()
    )

    add_check(
        all_checks,
        method,
        "Infinite numeric values",
        1 if infinite_count == 0 else 0,
        1,
        f"Infinite values: {infinite_count}"
    )

    positive_odds_columns = [
        "home_last", "draw_last", "away_last",
        "home_open", "draw_open", "away_open"
    ]

    non_positive_count = int(
        (df[positive_odds_columns] <= 0)
        .sum()
        .sum()
    )

    add_check(
        all_checks,
        method,
        "Positive odds",
        1 if non_positive_count == 0 else 0,
        1,
        f"Non-positive odds cells: {non_positive_count}"
    )

    # --------------------------------------------------------
    # B. STRUCTURAL NUMERIC RELATIONSHIPS
    # --------------------------------------------------------

    for outcome in ["home", "draw", "away"]:

        minimum = df[f"{outcome}_min"]
        mean = df[f"{outcome}_mean"]
        maximum = df[f"{outcome}_max"]
        std = df[f"{outcome}_std"]

        valid_range = (
            (minimum <= mean + NUMERIC_TOLERANCE)
            & (mean <= maximum + NUMERIC_TOLERANCE)
        )

        add_check(
            all_checks,
            method,
            f"{outcome}: min <= mean <= max",
            int(valid_range.sum()),
            len(df)
        )

        valid_std = std >= 0

        add_check(
            all_checks,
            method,
            f"{outcome}: std >= 0",
            int(valid_std.sum()),
            len(df)
        )

    valid_record_count = (
        df["odds_record_count"] >= 1
    )

    add_check(
        all_checks,
        method,
        "Odds record count >= 1",
        int(valid_record_count.sum()),
        len(df)
    )

    # --------------------------------------------------------
    # C. CHANGE AND PERCENTAGE RELATIONSHIPS
    # --------------------------------------------------------

    for outcome in ["home", "draw", "away"]:

        expected_change = (
            df[f"{outcome}_last"]
            - df[f"{outcome}_open"]
        )

        actual_change = df[f"{outcome}_change"]

        change_match = np.isclose(
            actual_change,
            expected_change,
            rtol=1e-4,
            atol=1e-4,
            equal_nan=False
        )

        add_check(
            all_checks,
            method,
            f"{outcome}: change = last - open",
            int(change_match.sum()),
            len(df)
        )

        expected_pct = (
            expected_change
            / df[f"{outcome}_open"]
        ) * 100

        actual_pct = df[f"{outcome}_change_pct"]

        pct_match = np.isclose(
            actual_pct,
            expected_pct,
            rtol=1e-4,
            atol=1e-4,
            equal_nan=False
        )

        add_check(
            all_checks,
            method,
            f"{outcome}: change_pct consistency",
            int(pct_match.sum()),
            len(df)
        )

    # --------------------------------------------------------
    # D. FAVORITE CONSISTENCY
    # --------------------------------------------------------

    expected_opening_favorite = df.apply(
        lambda row: expected_favorite(row, "open"),
        axis=1
    )

    expected_last_favorite = df.apply(
        lambda row: expected_favorite(row, "last"),
        axis=1
    )

    actual_opening_favorite = (
        df["opening_favorite"].map(normalize_text)
    )

    actual_last_favorite = (
        df["last_favorite"].map(normalize_text)
    )

    opening_match = (
        actual_opening_favorite
        == expected_opening_favorite
    )

    last_match = (
        actual_last_favorite
        == expected_last_favorite
    )

    add_check(
        all_checks,
        method,
        "Opening favorite consistency",
        int(opening_match.sum()),
        len(df)
    )

    add_check(
        all_checks,
        method,
        "Last favorite consistency",
        int(last_match.sum()),
        len(df)
    )

    expected_changed = (
        expected_opening_favorite
        != expected_last_favorite
    )

    actual_changed = df["favorite_changed"].map(
        favorite_changed_value
    )

    interpretable = actual_changed.notna()

    if interpretable.sum() > 0:

        changed_match = (
            actual_changed[interpretable]
            == expected_changed[interpretable]
        )

        add_check(
            all_checks,
            method,
            "Favorite changed consistency",
            int(changed_match.sum()),
            int(interpretable.sum()),
            f"Interpretable labels: {int(interpretable.sum())}"
        )

    else:

        add_check(
            all_checks,
            method,
            "Favorite changed consistency",
            0,
            0,
            "Could not interpret labels"
        )

    # --------------------------------------------------------
    # E. MOVEMENT DIRECTION
    # --------------------------------------------------------

    for outcome in ["home", "draw", "away"]:

        expected = df[
            f"{outcome}_change_pct"
        ].apply(expected_movement)

        actual = df[
            f"{outcome}_movement_direction"
        ].map(normalize_text)

        match = actual == expected

        add_check(
            all_checks,
            method,
            f"{outcome} movement direction consistency",
            int(match.sum()),
            len(df)
        )

    # --------------------------------------------------------
    # F. ODDS BAND CONSISTENCY
    # --------------------------------------------------------

    band_columns = {
        "home_open_odds_band": "home_open",
        "draw_open_odds_band": "draw_open",
        "away_open_odds_band": "away_open"
    }

    for category_col, numeric_col in band_columns.items():

        expected = df[numeric_col].apply(
            expected_odds_band
        )

        actual = df[category_col].map(normalize_text)

        match = actual == expected

        add_check(
            all_checks,
            method,
            f"{category_col} consistency",
            int(match.sum()),
            len(df)
        )

    # Opening favorite odds band

    opening_min = df[
        ["home_open", "draw_open", "away_open"]
    ].min(axis=1)

    expected_opening_band = opening_min.apply(
        expected_odds_band
    )

    actual_opening_band = (
        df["opening_favorite_odds_band"]
        .map(normalize_text)
    )

    opening_band_match = (
        actual_opening_band == expected_opening_band
    )

    add_check(
        all_checks,
        method,
        "Opening favorite odds band consistency",
        int(opening_band_match.sum()),
        len(df)
    )

    # Last favorite odds band

    last_min = df[
        ["home_last", "draw_last", "away_last"]
    ].min(axis=1)

    expected_last_band = last_min.apply(
        expected_odds_band
    )

    actual_last_band = (
        df["last_favorite_odds_band"]
        .map(normalize_text)
    )

    last_band_match = (
        actual_last_band == expected_last_band
    )

    add_check(
        all_checks,
        method,
        "Last favorite odds band consistency",
        int(last_band_match.sum()),
        len(df)
    )

    # --------------------------------------------------------
    # G. CATEGORICAL VALUE DISTRIBUTIONS
    # --------------------------------------------------------

    for col in categorical_columns:

        for value, count in (
            df[col].value_counts(dropna=False).items()
        ):

            all_category_values.append({
                "method": method.upper(),
                "feature": col,
                "value": str(value),
                "count": int(count)
            })

        masked_count = int(
            test_mask[col].astype(bool).sum()
        )

        all_feature_checks.append({
            "method": method.upper(),
            "feature": col,
            "masked_cells": masked_count,
            "remaining_missing": int(df[col].isna().sum()),
            "unique_values": int(df[col].nunique())
        })

    print("Validation completed for", method.upper())


# ============================================================
# 4. SAVE REPORTS
# ============================================================

checks_df = pd.DataFrame(all_checks)

checks_df.to_csv(
    OUTPUT_DIR / "validation_checks.csv",
    index=False
)

feature_df = pd.DataFrame(all_feature_checks)

feature_df.to_csv(
    OUTPUT_DIR / "categorical_feature_summary.csv",
    index=False
)

category_values_df = pd.DataFrame(
    all_category_values
)

category_values_df.to_csv(
    OUTPUT_DIR / "categorical_value_distribution.csv",
    index=False
)


# ============================================================
# 5. OVERALL SUMMARY
# ============================================================

summary = (
    checks_df
    .groupby("method")
    .agg(
        total_checks=("check", "count"),
        total_passed=("passed", "sum"),
        total_failed=("failed", "sum")
    )
    .reset_index()
)

summary["overall_pass_rate"] = (
    summary["total_passed"]
    / (
        summary["total_passed"]
        + summary["total_failed"]
    )
    * 100
)

summary.to_csv(
    OUTPUT_DIR / "validation_summary.csv",
    index=False
)


# ============================================================
# 6. PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("VALIDATION SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

print("\n" + "=" * 70)
print("FAILED CHECKS")
print("=" * 70)

failed = checks_df[
    checks_df["failed"] > 0
]

if failed.empty:

    print("No failed checks.")

else:

    print(
        failed[
            [
                "method",
                "check",
                "passed",
                "total",
                "failed",
                "pass_rate",
                "details"
            ]
        ].to_string(index=False)
    )

print("\n" + "=" * 70)
print("CATEGORICAL FEATURE SUMMARY")
print("=" * 70)

print(feature_df.to_string(index=False))

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):
    print("-", file.name)

print("\nSTEP 6.2 COMPLETED")
