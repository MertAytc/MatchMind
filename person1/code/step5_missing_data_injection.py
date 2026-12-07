
import pandas as pd
import numpy as np
from pathlib import Path

# Directories
INPUT_DIR = Path("data/model_a_categorical")
OUTPUT_DIR = Path("data/missing_data_experiment")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Reproducibility
RANDOM_STATE = 42
MISSING_RATE = 0.05

files = {
    "Bet365": "bet365_features.parquet",
    "Pinnacle": "pinnacle_features.parquet",
    "SBOBET": "sbobet_features.parquet",
    "Singbet": "singbet_features.parquet"
}

# Columns that must never be used as model predictors
EXCLUDED_COLUMNS = [
    "bookmaker",
    "match_id",
    "first_odds_time",
    "last_odds_time",
    "kickoff_utc",
    "prediction_time",
    "target"
]

summary = []

for bookmaker, filename in files.items():

    print("\n" + "=" * 70)
    print(f"BOOKMAKER: {bookmaker}")
    print("=" * 70)

    df = pd.read_parquet(INPUT_DIR / filename)

    # Identify predictor columns
    feature_cols = [
        col for col in df.columns
        if col not in EXCLUDED_COLUMNS
    ]

    X = df[feature_cols].copy()

    # Check original data
    original_missing = X.isna().sum().sum()

    if original_missing > 0:
        raise ValueError(
            f"{bookmaker}: Original predictors already contain "
            f"{original_missing} missing values."
        )

    # Calculate number of cells to mask
    total_cells = X.shape[0] * X.shape[1]
    n_missing = round(total_cells * MISSING_RATE)

    # Generate reproducible random cell positions
    rng = np.random.default_rng(RANDOM_STATE)

    selected_positions = rng.choice(
        total_cells,
        size=n_missing,
        replace=False
    )

    row_positions, col_positions = np.unravel_index(
        selected_positions,
        X.shape
    )

    # Create a boolean mask
    mask = pd.DataFrame(
        False,
        index=X.index,
        columns=feature_cols
    )

    mask_values = mask.to_numpy(copy=True)
    mask_values[row_positions, col_positions] = True

    mask = pd.DataFrame(
        mask_values,
        index=X.index,
        columns=feature_cols
    )

    # Inject missing values
    X_masked = X.copy()

    for col in feature_cols:
        X_masked[col] = X_masked[col].mask(mask[col])

    # Reconstruct full dataset
    masked_df = df.copy()

    for col in feature_cols:
        masked_df[col] = X_masked[col]

    # Save masked data and mask separately
    output_data = OUTPUT_DIR / filename
    output_mask = OUTPUT_DIR / filename.replace(
        ".parquet",
        "_mask.parquet"
    )

    masked_df.to_parquet(output_data, index=False)
    mask.to_parquet(output_mask, index=False)

    # Validation
    actual_missing = X_masked.isna().sum().sum()
    actual_rate = actual_missing / total_cells

    print("Original shape:", df.shape)
    print("Predictor count:", len(feature_cols))
    print("Total predictor cells:", total_cells)
    print("Expected missing cells:", n_missing)
    print("Actual missing cells:", actual_missing)
    print(f"Missing rate: {actual_rate:.4%}")

    print("\nMissing values by feature:")
    print(X_masked.isna().sum()[lambda s: s > 0].to_string())

    print("\nTarget missing values:", masked_df["target"].isna().sum())

    print("Saved masked dataset:", output_data)
    print("Saved mask:", output_mask)

    summary.append({
        "bookmaker": bookmaker,
        "rows": len(df),
        "predictor_count": len(feature_cols),
        "total_cells": total_cells,
        "missing_cells": actual_missing,
        "missing_rate": actual_rate
    })

# Final summary
summary_df = pd.DataFrame(summary)

summary_path = OUTPUT_DIR / "missing_data_summary.csv"
summary_df.to_csv(summary_path, index=False)

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(summary_df.to_string(index=False))

print("\nSummary saved:", summary_path)
print("\nProcess completed successfully.")
