
import pandas as pd
import numpy as np

# ==========================================
# STEP 4.1 - OUTLIER INVESTIGATION
# ==========================================

bookmakers = ["bet365", "pinnacle", "sbobet", "singbet"]

matches = pd.read_parquet("data/matches.parquet")
odds = pd.read_parquet("data/odds_1x2.parquet")

matches["kickoff_utc"] = pd.to_datetime(
    matches["kickoff_utc"], utc=True
)

odds["ts_utc"] = pd.to_datetime(
    odds["ts_utc"], utc=True
)

odds = odds.merge(
    matches[
        ["match_id", "kickoff_utc", "home_team", "away_team"]
    ],
    on="match_id",
    how="inner",
    validate="many_to_one"
)

odds["prediction_time"] = (
    odds["kickoff_utc"] - pd.Timedelta(minutes=5)
)

# Only observations available at prediction time
odds = odds[
    (odds["ts_utc"] <= odds["prediction_time"]) &
    (odds["phase"].isin(["open", "prematch"]))
].copy()

for bookmaker in bookmakers:

    print("\n" + "=" * 75)
    print(f"BOOKMAKER: {bookmaker.upper()}")
    print("=" * 75)

    data = odds[odds["bookmaker"].str.lower() == bookmaker].copy()

    # --------------------------------------
    # 1. OPENING TIMESTAMP VALIDATION
    # --------------------------------------

    first_records = (
        data.sort_values("ts_utc")
        .groupby("match_id")
        .first()
        .reset_index()
    )

    opening_records = (
        data[data["phase"] == "open"]
        .sort_values("ts_utc")
        .groupby("match_id")
        .first()
        .reset_index()
    )

    comparison = first_records[
        ["match_id", "ts_utc", "phase"]
    ].merge(
        opening_records[
            ["match_id", "ts_utc", "phase"]
        ],
        on="match_id",
        suffixes=("_first", "_open"),
        how="inner"
    )

    not_first = (
        comparison["ts_utc_first"] !=
        comparison["ts_utc_open"]
    ).sum()

    print("\n--- OPENING RECORD VALIDATION ---")
    print("Matches with opening records:", len(opening_records))
    print("Opening records not earliest:", not_first)

    # --------------------------------------
    # 2. EXTREME ODDS CHANGES
    # --------------------------------------

    feature_path = (
        f"data/model_a_features/{bookmaker}_features.parquet"
    )

    features = pd.read_parquet(feature_path)

    teams = matches[
        ["match_id", "home_team", "away_team"]
    ]

    features = features.merge(
        teams,
        on="match_id",
        how="left",
        validate="one_to_one"
    )

    for outcome in ["home", "draw", "away"]:

        print(f"\n--- TOP 10 ABSOLUTE {outcome.upper()} CHANGES ---")

        features["abs_change"] = (
            features[f"{outcome}_change"].abs()
        )

        top = features.nlargest(10, "abs_change")

        print(
            top[
                [
                    "match_id",
                    "home_team",
                    "away_team",
                    f"{outcome}_open",
                    f"{outcome}_last",
                    f"{outcome}_change",
                    f"{outcome}_change_pct",
                    "odds_record_count",
                    "first_odds_time",
                    "last_odds_time"
                ]
            ].to_string(index=False)
        )

    # --------------------------------------
    # 3. EXTREME VOLATILITY
    # --------------------------------------

    print("\n--- TOP 10 HOME ODDS VOLATILITY ---")

    top_volatility = features.nlargest(10, "home_std")

    print(
        top_volatility[
            [
                "match_id",
                "home_team",
                "away_team",
                "home_open",
                "home_last",
                "home_std",
                "home_min",
                "home_max",
                "odds_record_count"
            ]
        ].to_string(index=False)
    )

    # --------------------------------------
    # 4. VERY HIGH ODDS RECORD COUNTS
    # --------------------------------------

    print("\n--- TOP 10 RECORD COUNTS ---")

    print(
        features.nlargest(10, "odds_record_count")[
            [
                "match_id",
                "home_team",
                "away_team",
                "odds_record_count",
                "first_odds_time",
                "last_odds_time"
            ]
        ].to_string(index=False)
    )

    # --------------------------------------
    # 5. OPENING TO FIRST OBSERVATION CHECK
    # --------------------------------------

    print("\n--- FIRST OBSERVATION PHASE ---")
    print(first_records["phase"].value_counts())

print("\n" + "=" * 75)
print("STEP 4.1 COMPLETED")
print("=" * 75)
