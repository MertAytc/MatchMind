
import pandas as pd

# ==========================================
# 1. VERİ SETLERİNİ OKU
# ==========================================

matches = pd.read_parquet("data/matches.parquet")
odds = pd.read_parquet("data/odds_1x2.parquet")

print("=" * 60)
print("STEP 2 - TIME ANALYSIS")
print("=" * 60)

# ==========================================
# 2. ZAMAN SÜTUNLARINI DATETIME'A ÇEVİR
# ==========================================

matches["kickoff_utc"] = pd.to_datetime(
    matches["kickoff_utc"],
    utc=True,
    errors="coerce"
)

odds["ts_utc"] = pd.to_datetime(
    odds["ts_utc"],
    utc=True,
    errors="coerce"
)

print("\n--- TIMESTAMP CONTROL ---")
print("Invalid kickoff timestamps:", matches["kickoff_utc"].isna().sum())
print("Invalid odds timestamps:", odds["ts_utc"].isna().sum())

# ==========================================
# 3. MAÇ BAŞLANGIÇ ZAMANINI ORANLARA EKLE
# ==========================================

odds = odds.merge(
    matches[["match_id", "kickoff_utc"]],
    on="match_id",
    how="left",
    validate="many_to_one"
)

print("\n--- MATCH JOIN CONTROL ---")
print("Total odds records:", len(odds))
print("Records without kickoff:", odds["kickoff_utc"].isna().sum())

# ==========================================
# 4. MAÇ ÖNCESİ / MAÇ SIRASI ZAMAN KONTROLÜ
# ==========================================

odds["time_status"] = "unknown"

valid_time = (
    odds["ts_utc"].notna()
    & odds["kickoff_utc"].notna()
)

odds.loc[
    valid_time & (odds["ts_utc"] < odds["kickoff_utc"]),
    "time_status"
] = "before_kickoff"

odds.loc[
    valid_time & (odds["ts_utc"] >= odds["kickoff_utc"]),
    "time_status"
] = "at_or_after_kickoff"

print("\n--- TIME STATUS DISTRIBUTION ---")
print(odds["time_status"].value_counts(dropna=False))

# ==========================================
# 5. BOOKMAKER BAZINDA KAYIT SAYILARI
# ==========================================

print("\n--- BOOKMAKER DISTRIBUTION ---")
print(odds["bookmaker"].value_counts(dropna=False))

print("\n--- BOOKMAKER x TIME STATUS ---")
print(
    pd.crosstab(
        odds["bookmaker"],
        odds["time_status"]
    )
)

# ==========================================
# 6. PHASE DAĞILIMI
# ==========================================

print("\n--- PHASE DISTRIBUTION ---")
print(odds["phase"].value_counts(dropna=False))

print("\n--- PHASE x TIME STATUS ---")
print(
    pd.crosstab(
        odds["phase"],
        odds["time_status"]
    )
)

# ==========================================
# 7. BOOKMAKER BAZINDA MAÇ SAYISI
# ==========================================

print("\n--- UNIQUE MATCHES PER BOOKMAKER ---")

print(
    odds.groupby("bookmaker")["match_id"]
    .nunique()
)

# ==========================================
# 8. TEKRAR EDEN ZAMAN KAYITLARI
# ==========================================

duplicate_count = odds.duplicated(
    subset=["match_id", "bookmaker", "ts_utc", "seq"]
).sum()

print("\n--- DUPLICATE CONTROL ---")
print("Duplicate odds records:", duplicate_count)

# ==========================================
# 9. ZAMAN ARALIĞI
# ==========================================

print("\n--- TIMESTAMP RANGE ---")
print("First odds timestamp:", odds["ts_utc"].min())
print("Last odds timestamp:", odds["ts_utc"].max())

# ==========================================
# 10. BOOKMAKER ÖRNEK KAYITLARI
# ==========================================

print("\n--- SAMPLE RECORDS ---")

for bookmaker in sorted(odds["bookmaker"].dropna().unique()):

    print(f"\nBookmaker: {bookmaker}")

    sample = odds[
        (odds["bookmaker"] == bookmaker)
        & (odds["time_status"] == "before_kickoff")
    ].head(5)

    print(
        sample[
            [
                "match_id",
                "ts_utc",
                "kickoff_utc",
                "phase",
                "home",
                "draw",
                "away"
            ]
        ].to_string(index=False)
    )

print("\n" + "=" * 60)
print("STEP 2 COMPLETED")
print("=" * 60)
