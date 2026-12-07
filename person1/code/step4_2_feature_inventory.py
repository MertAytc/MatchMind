
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/model_a_features")

files = {
    "Bet365": "bet365_features.parquet",
    "Pinnacle": "pinnacle_features.parquet",
    "SBOBET": "sbobet_features.parquet",
    "Singbet": "singbet_features.parquet"
}

for bookmaker, filename in files.items():

    print("\n" + "=" * 70)
    print(f"BOOKMAKER: {bookmaker}")
    print("=" * 70)

    df = pd.read_parquet(DATA_DIR / filename)

    print("\nShape:", df.shape)

    print("\nColumn names and data types:")
    print(df.dtypes.to_string())

    print("\nNumeric columns:")
    print(df.select_dtypes(include="number").columns.tolist())

    print("\nCategorical columns:")
    print(df.select_dtypes(include=["object", "category", "bool"]).columns.tolist())

    print("\nTarget distribution:")
    print(df["target"].value_counts())

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))
