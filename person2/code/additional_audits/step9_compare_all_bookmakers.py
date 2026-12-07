from pathlib import Path
import pandas as pd

BASE = Path("data")

BOOKMAKERS = ["bet365", "pinnacle", "sbobet", "singbet"]

FILES = {
    "imputation": "imputation_comparison.csv",
    "utility": "trtr_tstr_utility.csv",
    "correlation": "correlation_similarity.csv",
}

for category, filename in FILES.items():
    print("\n" + "=" * 80)
    print(category.upper())
    print("=" * 80)

    frames = []

    for bookmaker in BOOKMAKERS:
        path = BASE / (
            "imputation_final" if category == "imputation"
            else "synthetic_data"
        ) / bookmaker / filename

        if not path.exists():
            print(f"{bookmaker}: Dosya bulunamadı: {path}")
            continue

        df = pd.read_csv(path)
        df.insert(0, "bookmaker", bookmaker)
        frames.append(df)

        print(f"\n{bookmaker.upper()}")
        print(df.to_string(index=False))

    if frames:
        result = pd.concat(frames, ignore_index=True)
        output = BASE / f"all_bookmakers_{category}.csv"
        result.to_csv(output, index=False)
        print(f"\nBirleştirilmiş dosya kaydedildi: {output}")