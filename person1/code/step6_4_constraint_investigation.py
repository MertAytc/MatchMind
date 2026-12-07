import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# STEP 6.4 - CONSTRAINT VIOLATION INVESTIGATION
# Bet365
# Diagnostic only: Does NOT modify imputed datasets
# ============================================================

BASE = Path("data")
SPLIT = BASE / "train_test_split"
ORIGINAL_DIR = BASE / "model_a_categorical"
CORRECTED = BASE / "imputation_consistency" / "bet365"
OUT = BASE / "imputation_investigation" / "bet365"

OUT.mkdir(parents=True, exist_ok=True)

METHODS = ["mean", "knn", "iterative"]
OUTCOMES = ["home", "draw", "away"]
TOL = 1e-9

print("=" * 72)
print("STEP 6.4 - CONSTRAINT VIOLATION INVESTIGATION")
print("Diagnostic only: no data will be modified.")
print("=" * 72)


# ============================================================
# 1. LOAD AND ALIGN DATA
# ============================================================

masked_test = pd.read_parquet(
    SPLIT / "bet365_test.parquet"
)

mask = pd.read_parquet(
    SPLIT / "bet365_test_mask.parquet"
)

original = pd.read_parquet(
    ORIGINAL_DIR / "bet365_features.parquet"
)

if len(masked_test) != len(mask):
    raise ValueError(
        "Test data and mask row counts do not match."
    )

if not masked_test["match_id"].is_unique:
    raise ValueError("match_id is not unique in test data.")

if not original["match_id"].is_unique:
    raise ValueError("match_id is not unique in original data.")

original_test = (
    original.set_index("match_id")
    .loc[masked_test["match_id"]]
    .reset_index()
)

if not original_test["match_id"].equals(
    masked_test["match_id"]
):
    raise ValueError("Original data alignment failed.")

# Mask file has no match_id.
# Its row order must match the Step 5.1 split.

for col in mask.columns:
    mask[col] = (
        mask[col]
        .fillna(False)
        .astype(bool)
    )

print(f"Test rows: {len(masked_test):,}")
print(f"Mask rows: {len(mask):,}")
print("Original data aligned by match_id.")
print("Mask alignment relies on preserved row order.")


def mask_array(feature):

    if feature not in mask.columns:
        return np.zeros(len(mask), dtype=bool)

    return mask[feature].to_numpy(dtype=bool)


# ============================================================
# 2. INVESTIGATE min <= mean <= max VIOLATIONS
# ============================================================

range_rows = []

for method in METHODS:

    path = (
        CORRECTED
        / f"{method}_test_corrected.parquet"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_parquet(path)

    if not df["match_id"].equals(
        masked_test["match_id"]
    ):
        raise ValueError(
            f"{method}: match_id order mismatch."
        )

    for outcome in OUTCOMES:

        cmin = f"{outcome}_min"
        cmean = f"{outcome}_mean"
        cmax = f"{outcome}_max"

        bad_min = (
            df[cmin] > df[cmean] + TOL
        )

        bad_max = (
            df[cmean] > df[cmax] + TOL
        )

        positions = np.flatnonzero(
            (bad_min | bad_max).to_numpy()
        )

        min_mask = mask_array(cmin)
        mean_mask = mask_array(cmean)
        max_mask = mask_array(cmax)

        for i in positions:

            orig_min = original_test.iloc[i][cmin]
            orig_mean = original_test.iloc[i][cmean]
            orig_max = original_test.iloc[i][cmax]

            original_consistent = (
                orig_min <= orig_mean + TOL
                and orig_mean <= orig_max + TOL
            )

            parts = []

            if bool(bad_min.iloc[i]):
                parts.append("min > mean")

            if bool(bad_max.iloc[i]):
                parts.append("mean > max")

            related_masked = bool(
                min_mask[i]
                or mean_mask[i]
                or max_mask[i]
            )

            range_rows.append({

                "method": method.upper(),

                "match_id": df.iloc[i]["match_id"],

                "outcome": outcome,

                "violation": " | ".join(parts),

                "min_value": df.iloc[i][cmin],

                "mean_value": df.iloc[i][cmean],

                "max_value": df.iloc[i][cmax],

                "min_was_masked": bool(min_mask[i]),

                "mean_was_masked": bool(mean_mask[i]),

                "max_was_masked": bool(max_mask[i]),

                "any_related_value_was_masked": related_masked,

                "original_min": orig_min,

                "original_mean": orig_mean,

                "original_max": orig_max,

                "original_triplet_consistent": original_consistent

            })


range_columns = [
    "method",
    "match_id",
    "outcome",
    "violation",
    "min_value",
    "mean_value",
    "max_value",
    "min_was_masked",
    "mean_was_masked",
    "max_was_masked",
    "any_related_value_was_masked",
    "original_min",
    "original_mean",
    "original_max",
    "original_triplet_consistent"
]

range_details = pd.DataFrame(
    range_rows,
    columns=range_columns
)

range_details.to_csv(
    OUT / "range_violation_details.csv",
    index=False
)


# ============================================================
# 3. CREATE RANGE VIOLATION SUMMARY
# ============================================================

summary_rows = []

for method in METHODS:

    for outcome in OUTCOMES:

        part = range_details[
            (range_details["method"] == method.upper())
            & (range_details["outcome"] == outcome)
        ]

        summary_rows.append({

            "method": method.upper(),

            "outcome": outcome,

            "rows_with_violation": len(part),

            "involving_masked_value": (
                int(
                    part["any_related_value_was_masked"].sum()
                )
                if len(part) else 0
            ),

            "no_related_value_masked": (
                int(
                    (~part["any_related_value_was_masked"]).sum()
                )
                if len(part) else 0
            ),

            "original_triplet_inconsistent": (
                int(
                    (~part["original_triplet_consistent"]).sum()
                )
                if len(part) else 0
            )

        })


range_summary = pd.DataFrame(summary_rows)

range_summary.to_csv(
    OUT / "range_violation_summary.csv",
    index=False
)


# ============================================================
# 4. INVESTIGATE odds_record_count VIOLATIONS
# ============================================================

count_rows = []

count_mask = mask_array("odds_record_count")

for method in METHODS:

    df = pd.read_parquet(
        CORRECTED
        / f"{method}_test_corrected.parquet"
    )

    if not df["match_id"].equals(
        masked_test["match_id"]
    ):
        raise ValueError(
            f"{method}: match_id order mismatch."
        )

    values = pd.to_numeric(
        df["odds_record_count"],
        errors="coerce"
    )

    invalid = (
        values.isna()
        | (values < 1)
        | (
            np.abs(values - values.round())
            > TOL
        )
    )

    positions = np.flatnonzero(
        invalid.to_numpy()
    )

    for i in positions:

        original_value = (
            original_test.iloc[i]["odds_record_count"]
        )

        count_rows.append({

            "method": method.upper(),

            "match_id": df.iloc[i]["match_id"],

            "imputed_value": values.iloc[i],

            "was_masked": bool(count_mask[i]),

            "original_value": original_value,

            "original_value_is_valid": (
                pd.notna(original_value)
                and original_value >= 1
                and abs(
                    original_value - round(original_value)
                ) <= TOL
            )

        })


# IMPORTANT:
# Explicit columns prevent KeyError when count_rows is empty.

count_columns = [
    "method",
    "match_id",
    "imputed_value",
    "was_masked",
    "original_value",
    "original_value_is_valid"
]

count_details = pd.DataFrame(
    count_rows,
    columns=count_columns
)

count_details.to_csv(
    OUT / "odds_record_count_violation_details.csv",
    index=False
)


# ============================================================
# 5. CREATE COUNT VIOLATION SUMMARY
# ============================================================

count_summary_rows = []

for method in METHODS:

    part = count_details[
        count_details["method"] == method.upper()
    ]

    count_summary_rows.append({

        "method": method.upper(),

        "invalid_rows": len(part),

        "invalid_masked_rows": (
            int(part["was_masked"].sum())
            if len(part) else 0
        ),

        "invalid_unmasked_rows": (
            int((~part["was_masked"]).sum())
            if len(part) else 0
        )

    })


count_summary = pd.DataFrame(
    count_summary_rows
)

count_summary.to_csv(
    OUT / "odds_record_count_violation_summary.csv",
    index=False
)


# ============================================================
# 6. CHECK ORIGINAL SOURCE DATA INTEGRITY
# ============================================================

source_rows = []

for outcome in OUTCOMES:

    cmin = f"{outcome}_min"
    cmean = f"{outcome}_mean"
    cmax = f"{outcome}_max"

    invalid_source = (
        (
            original_test[cmin]
            > original_test[cmean] + TOL
        )
        |
        (
            original_test[cmean]
            > original_test[cmax] + TOL
        )
    )

    source_rows.append({

        "outcome": outcome,

        "original_rows_with_range_violation": int(
            invalid_source.sum()
        ),

        "total_rows": len(original_test)

    })


source_summary = pd.DataFrame(source_rows)

source_summary.to_csv(
    OUT / "original_range_integrity_summary.csv",
    index=False
)


# ============================================================
# 7. PRINT RESULTS
# ============================================================

print("\n" + "=" * 72)
print("MIN / MEAN / MAX VIOLATIONS")
print("=" * 72)

print(
    range_summary.to_string(index=False)
)


print("\n" + "=" * 72)
print("ODDS_RECORD_COUNT VIOLATIONS")
print("=" * 72)

print(
    count_summary.to_string(index=False)
)


print("\n" + "=" * 72)
print("ORIGINAL DATA RANGE INTEGRITY")
print("=" * 72)

print(
    source_summary.to_string(index=False)
)


# ============================================================
# 8. OUTPUT FILES
# ============================================================

print("\nSaved diagnostic files:")

print(" - range_violation_details.csv")

print(" - range_violation_summary.csv")

print(" - odds_record_count_violation_details.csv")

print(" - odds_record_count_violation_summary.csv")

print(" - original_range_integrity_summary.csv")

print("\nOutput directory:", OUT)

print("\nSTEP 6.4 COMPLETED.")
print("No imputed dataset was changed.")