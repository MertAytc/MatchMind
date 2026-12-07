
import pandas as pd
from pathlib import Path

INPUT_DIR = Path("data/missing_data_experiment")
OUTPUT_DIR = Path("data/train_test_split")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = {
    "Bet365": "bet365_features.parquet",
    "Pinnacle": "pinnacle_features.parquet",
    "SBOBET": "sbobet_features.parquet",
    "Singbet": "singbet_features.parquet"
}

TRAIN_RATIO = 0.80

summary = []

for bookmaker, filename in files.items():

    print("\n" + "=" * 70)
    print(f"BOOKMAKER: {bookmaker}")
    print("=" * 70)

    # Load masked dataset and its mask
    df = pd.read_parquet(INPUT_DIR / filename)

    mask_filename = filename.replace(
        ".parquet",
        "_mask.parquet"
    )

    mask = pd.read_parquet(INPUT_DIR / mask_filename)

    # Sort chronologically
    df = df.sort_values(
        "kickoff_utc"
    ).reset_index(drop=True)

    # Apply exactly the same ordering to the mask
    # The mask was saved with the original row order.
    original = pd.read_parquet(INPUT_DIR / filename)

    sorted_positions = (
        original.reset_index()
        .sort_values("kickoff_utc")
        .index
    )

    mask = mask.iloc[sorted_positions].reset_index(drop=True)

    # Chronological split
    split_index = int(len(df) * TRAIN_RATIO)

    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()

    train_mask = mask.iloc[:split_index].copy()
    test_mask = mask.iloc[split_index:].copy()

    # Save datasets
    train_df.to_parquet(
        OUTPUT_DIR / f"{bookmaker.lower()}_train.parquet",
        index=False
    )

    test_df.to_parquet(
        OUTPUT_DIR / f"{bookmaker.lower()}_test.parquet",
        index=False
    )

    train_mask.to_parquet(
        OUTPUT_DIR / f"{bookmaker.lower()}_train_mask.parquet",
        index=False
    )

    test_mask.to_parquet(
        OUTPUT_DIR / f"{bookmaker.lower()}_test_mask.parquet",
        index=False
    )

    # Check chronological separation
    train_last_date = train_df["kickoff_utc"].max()
    test_first_date = test_df["kickoff_utc"].min()

    no_overlap = train_last_date <= test_first_date

    # Check missing rates
    excluded = [
        "bookmaker",
        "match_id",
        "first_odds_time",
        "last_odds_time",
        "kickoff_utc",
        "prediction_time",
        "target"
    ]

    feature_cols = [
        col for col in train_df.columns
        if col not in excluded
    ]

    train_missing_rate = (
        train_df[feature_cols].isna().sum().sum()
        / (len(train_df) * len(feature_cols))
    )

    test_missing_rate = (
        test_df[feature_cols].isna().sum().sum()
        / (len(test_df) * len(feature_cols))
    )

    print("Total rows:", len(df))
    print("Train rows:", len(train_df))
    print("Test rows:", len(test_df))

    print("\nTrain date range:")
    print(train_df["kickoff_utc"].min(), "to", train_last_date)

    print("\nTest date range:")
    print(test_first_date, "to", test_df["kickoff_utc"].max())

    print("\nChronological separation:", no_overlap)

    print(f"Train missing rate: {train_missing_rate:.4%}")
    print(f"Test missing rate: {test_missing_rate:.4%}")

    print(
        "Train mask missing cells:",
        train_mask.to_numpy().sum()
    )

    print(
        "Test mask missing cells:",
        test_mask.to_numpy().sum()
    )

    print(
        "Target missing values:",
        train_df["target"].isna().sum()
        + test_df["target"].isna().sum()
    )

    summary.append({
        "bookmaker": bookmaker,
        "total_rows": len(df),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_missing_rate": train_missing_rate,
        "test_missing_rate": test_missing_rate,
        "chronological_separation": no_overlap
    })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "split_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL TRAIN/TEST SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))

print("\nAll datasets saved successfully.")
