
import pandas as pd
import numpy as np

# ==========================================
# STEP 4 - FEATURE QUALITY CONTROL
# ==========================================

bookmakers = ["bet365", "pinnacle", "sbobet", "singbet"]

print("=" * 65)
print("STEP 4 - FEATURE QUALITY CONTROL")
print("=" * 65)

for bookmaker in bookmakers:

    path = f"data/model_a_features/{bookmaker}_features.parquet"
    df = pd.read_parquet(path)

    print("\n" + "=" * 65)
    print(f"BOOKMAKER: {bookmaker.upper()}")
    print("=" * 65)

    # 1. Dataset dimensions
    print("\n--- DATASET SIZE ---")
    print("Shape:", df.shape)

    # 2. Duplicate match records
    print("\n--- DUPLICATE CONTROL ---")
    print(
        "Duplicate match IDs:",
        df["match_id"].duplicated().sum()
    )

    # 3. Missing values
    print("\n--- MISSING VALUES ---")
    missing = df.isna().sum()
    print(missing[missing > 0])

    if missing.sum() == 0:
        print("No missing values.")

    # 4. Infinite values
    print("\n--- INFINITE VALUES ---")
    numeric = df.select_dtypes(include=np.number)
    infinite_count = np.isinf(numeric).sum().sum()
    print("Infinite values:", infinite_count)

    # 5. Invalid odds
    odds_columns = [
        "home_open", "draw_open", "away_open",
        "home_last", "draw_last", "away_last",
        "home_min", "draw_min", "away_min",
        "home_max", "draw_max", "away_max"
    ]

    invalid_odds = (df[odds_columns] <= 0).sum()
    print("\n--- NON-POSITIVE ODDS ---")
    print(invalid_odds[invalid_odds > 0])

    if (df[odds_columns] <= 0).sum().sum() == 0:
        print("No non-positive odds.")

    # 6. Time validation
    print("\n--- TIME VALIDATION ---")
    invalid_time = (
        df["last_odds_time"] > df["prediction_time"]
    ).sum()

    print("Records after prediction time:", invalid_time)

    # 7. Odds record count
    print("\n--- ODDS RECORD COUNT ---")
    print(df["odds_record_count"].describe())

    print(
        "Matches with only one observation:",
        (df["odds_record_count"] == 1).sum()
    )

    # 8. Opening vs last odds
    print("\n--- OPENING VS LAST ODDS ---")

    for outcome in ["home", "draw", "away"]:
        print(
            f"{outcome}:",
            "Opening mean =", round(df[f"{outcome}_open"].mean(), 4),
            "| Last mean =", round(df[f"{outcome}_last"].mean(), 4)
        )

    # 9. Target distribution
    print("\n--- TARGET DISTRIBUTION ---")
    print(df["target"].value_counts(dropna=False))

    # 10. Feature summary
    print("\n--- FEATURE SUMMARY ---")
    print(
        df[
            [
                "home_change",
                "draw_change",
                "away_change",
                "home_change_pct",
                "draw_change_pct",
                "away_change_pct",
                "home_std",
                "draw_std",
                "away_std"
            ]
        ].describe().round(4)
    )

print("\n" + "=" * 65)
print("STEP 4 COMPLETED")
print("=" * 65)
