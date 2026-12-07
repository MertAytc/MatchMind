
import os
import pandas as pd
import numpy as np

# ==================================================
# STEP 3 - FEATURE ENGINEERING
# Prediction time: 5 minutes before kickoff
# ==================================================

print("=" * 65)
print("STEP 3 - FEATURE ENGINEERING")
print("Prediction time: 5 minutes before kickoff")
print("=" * 65)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

matches = pd.read_parquet("data/matches.parquet")
odds = pd.read_parquet("data/odds_1x2.parquet")

matches["kickoff_utc"] = pd.to_datetime(
    matches["kickoff_utc"], utc=True
)

odds["ts_utc"] = pd.to_datetime(
    odds["ts_utc"], utc=True
)

# --------------------------------------------------
# 2. CREATE TARGET VARIABLE
# --------------------------------------------------

matches = matches[
    matches["ft_home"].notna() &
    matches["ft_away"].notna()
].copy()

matches["target"] = np.select(
    [
        matches["ft_home"] > matches["ft_away"],
        matches["ft_home"] == matches["ft_away"],
        matches["ft_home"] < matches["ft_away"]
    ],
    [
        "Home Win",
        "Draw",
        "Away Win"
    ],
    default=None
)

print("\nTarget distribution:")
print(matches["target"].value_counts())

# --------------------------------------------------
# 3. ADD PREDICTION CUTOFF
# --------------------------------------------------

matches["prediction_time"] = (
    matches["kickoff_utc"] - pd.Timedelta(minutes=5)
)

odds = odds.merge(
    matches[["match_id", "kickoff_utc", "prediction_time"]],
    on="match_id",
    how="inner",
    validate="many_to_one"
)

# --------------------------------------------------
# 4. KEEP ONLY PRE-MATCH RECORDS AVAILABLE
#    AT THE PREDICTION TIME
# --------------------------------------------------

eligible_odds = odds[
    (odds["ts_utc"] <= odds["prediction_time"]) &
    (odds["phase"].isin(["open", "prematch"]))
].copy()

print("\n--- TEMPORAL FILTER ---")
print("Original odds records:", len(odds))
print("Eligible odds records:", len(eligible_odds))
print(
    "Excluded records:",
    len(odds) - len(eligible_odds)
)

# --------------------------------------------------
# 5. EXTRACT OPENING ODDS
# --------------------------------------------------

opening = eligible_odds[
    eligible_odds["phase"] == "open"
].copy()

opening = opening.sort_values("ts_utc")

opening = opening.groupby(
    ["bookmaker", "match_id"],
    as_index=False
).first()

opening = opening[
    ["bookmaker", "match_id", "home", "draw", "away"]
].rename(
    columns={
        "home": "home_open",
        "draw": "draw_open",
        "away": "away_open"
    }
)

# --------------------------------------------------
# 6. CALCULATE PRE-MATCH ODDS STATISTICS
# --------------------------------------------------

eligible_odds = eligible_odds.sort_values("ts_utc")

statistics = eligible_odds.groupby(
    ["bookmaker", "match_id"]
).agg(
    home_last=("home", "last"),
    home_mean=("home", "mean"),
    home_std=("home", "std"),
    home_min=("home", "min"),
    home_max=("home", "max"),

    draw_last=("draw", "last"),
    draw_mean=("draw", "mean"),
    draw_std=("draw", "std"),
    draw_min=("draw", "min"),
    draw_max=("draw", "max"),

    away_last=("away", "last"),
    away_mean=("away", "mean"),
    away_std=("away", "std"),
    away_min=("away", "min"),
    away_max=("away", "max"),

    odds_record_count=("ts_utc", "count"),
    first_odds_time=("ts_utc", "min"),
    last_odds_time=("ts_utc", "max")
).reset_index()

# One observation per bookmaker and match
# Standard deviation is 0 when only one observation exists.
for column in ["home_std", "draw_std", "away_std"]:
    statistics[column] = statistics[column].fillna(0)

# --------------------------------------------------
# 7. COMBINE OPENING AND MOVEMENT FEATURES
# --------------------------------------------------

features = statistics.merge(
    opening,
    on=["bookmaker", "match_id"],
    how="left",
    validate="one_to_one"
)

# Absolute changes
for outcome in ["home", "draw", "away"]:
    features[f"{outcome}_change"] = (
        features[f"{outcome}_last"] -
        features[f"{outcome}_open"]
    )

    # Percentage changes
    features[f"{outcome}_change_pct"] = (
        features[f"{outcome}_change"] /
        features[f"{outcome}_open"]
    ) * 100

# --------------------------------------------------
# 8. ADD MATCH TARGET
# --------------------------------------------------

target_data = matches[
    ["match_id", "kickoff_utc", "prediction_time", "target"]
]

features = features.merge(
    target_data,
    on="match_id",
    how="left",
    validate="many_to_one"
)

# --------------------------------------------------
# 9. CREATE SEPARATE DATASETS
# --------------------------------------------------

os.makedirs("data/model_a_features", exist_ok=True)

bookmakers = [
    "Bet365",
    "Pinnacle",
    "SBOBET",
    "Singbet"
]

print("\n--- BOOKMAKER FEATURE DATASETS ---")

for bookmaker in bookmakers:

    bookmaker_data = features[
        features["bookmaker"] == bookmaker
    ].copy()

    bookmaker_data = bookmaker_data.sort_values(
        "kickoff_utc"
    )

    # Verify that the last odds observation is not
    # later than the prediction cutoff.
    invalid_times = (
        bookmaker_data["last_odds_time"] >
        bookmaker_data["prediction_time"]
    ).sum()

    missing_opening = bookmaker_data[
        ["home_open", "draw_open", "away_open"]
    ].isna().any(axis=1).sum()

    output_path = (
        f"data/model_a_features/"
        f"{bookmaker.lower()}_features.parquet"
    )

    bookmaker_data.to_parquet(
        output_path,
        index=False
    )

    print(f"\nBookmaker: {bookmaker}")
    print("Matches:", len(bookmaker_data))
    print("Missing opening odds:", missing_opening)
    print("Invalid time records:", invalid_times)
    print("Feature columns:", len(bookmaker_data.columns))
    print("Saved:", output_path)

print("\n" + "=" * 65)
print("STEP 3 COMPLETED")
print("=" * 65)
