
import pandas as pd
from pathlib import Path

INPUT_DIR = Path("data/model_a_features")
OUTPUT_DIR = Path("data/model_a_categorical")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = {
    "Bet365": "bet365_features.parquet",
    "Pinnacle": "pinnacle_features.parquet",
    "SBOBET": "sbobet_features.parquet",
    "Singbet": "singbet_features.parquet"
}

outcomes = ["home", "draw", "away"]

def movement_direction(value):
    if value > 1:
        return "Increased"
    elif value < -1:
        return "Decreased"
    return "Stable"

def odds_band(value):
    return pd.cut(
        value,
        bins=[0, 1.5, 2, 3, 5, 10, float("inf")],
        labels=[
            "Very_Low",
            "Low",
            "Medium",
            "High",
            "Very_High",
            "Extreme"
        ],
        include_lowest=True
    )

for bookmaker, filename in files.items():

    print("\n" + "=" * 60)
    print(f"BOOKMAKER: {bookmaker}")
    print("=" * 60)

    df = pd.read_parquet(INPUT_DIR / filename)

    # 1. Opening favorite
    opening_columns = [f"{x}_open" for x in outcomes]
    df["opening_favorite"] = (
        df[opening_columns].idxmin(axis=1)
        .str.replace("_open", "", regex=False)
        .str.title()
    )

    # 2. Last observed favorite
    last_columns = [f"{x}_last" for x in outcomes]
    df["last_favorite"] = (
        df[last_columns].idxmin(axis=1)
        .str.replace("_last", "", regex=False)
        .str.title()
    )

    # 3. Did the favorite change?
    df["favorite_changed"] = (
        df["opening_favorite"] != df["last_favorite"]
    ).map({True: "Yes", False: "No"})

    # 4-6. Movement direction for each outcome
    for outcome in outcomes:
        df[f"{outcome}_movement_direction"] = (
            df[f"{outcome}_change_pct"].apply(movement_direction)
        )

    # 7-9. Opening odds bands
    for outcome in outcomes:
        df[f"{outcome}_open_odds_band"] = odds_band(
            df[f"{outcome}_open"]
        )

    # 10-11. Favorite odds bands
    opening_favorite_odds = df[opening_columns].min(axis=1)
    last_favorite_odds = df[last_columns].min(axis=1)

    df["opening_favorite_odds_band"] = odds_band(
        opening_favorite_odds
    )

    df["last_favorite_odds_band"] = odds_band(
        last_favorite_odds
    )

    categorical_features = [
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

    for col in categorical_features:
        df[col] = df[col].astype("category")

    output_file = OUTPUT_DIR / filename
    df.to_parquet(output_file, index=False)

    print("Dataset shape:", df.shape)
    print("Categorical feature count:", len(categorical_features))
    print("Numeric predictor count: 25")
    print(
        "Categorical ratio:",
        f"{len(categorical_features) / (25 + len(categorical_features)) * 100:.2f}%"
    )

    print("\nCategorical feature distributions:")
    for col in categorical_features:
        print(f"\n{col}:")
        print(df[col].value_counts().to_dict())

    print("\nSaved:", output_file)
