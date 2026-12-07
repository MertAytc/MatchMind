import pandas as pd

FILES = [
    "data/matches.parquet",
    "data/match_closing.parquet",
    "data/odds_1x2.parquet"
]

for file in FILES:
    print("\n" + "=" * 70)
    print("DATASET:", file)
    print("=" * 70)

    df = pd.read_parquet(file)

    print("\nDataset Shape:", df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nFirst 15 Records:")
    print(df.head(15).to_string())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Records:", df.duplicated().sum())

    print("\nStatistical Summary:")
    print(df.describe(include="all").to_string())