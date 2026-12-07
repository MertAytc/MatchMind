import pandas as pd
import numpy as np
from pathlib import Path
from phase3_data_integrity import count_masked_changes, count_unmasked_changes, restore_unmasked_features

# ============================================================
# STEP 6.5 - CONSTRAINT-BASED IMPUTATION CORRECTION
# Bet365
# ============================================================

BASE = Path("data")

SPLIT = BASE / "train_test_split"

ORIGINAL_DIR = BASE / "model_a_categorical"

INPUT_DIR = BASE / "imputation_consistency_verified_v2" / "bet365"

OUTPUT_DIR = BASE / "imputation_phase3_candidate_v2" / "bet365"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ["mean", "knn", "iterative"]

OUTCOMES = ["home", "draw", "away"]

TOL = 1e-9

print("=" * 72)
print("STEP 6.5 - CONSTRAINT-BASED IMPUTATION CORRECTION")
print("=" * 72)


# ============================================================
# 1. LOAD DATA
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
    raise ValueError("Test and mask row counts do not match.")

original_test = (
    original.set_index("match_id")
    .loc[masked_test["match_id"]]
    .reset_index()
)

if not original_test["match_id"].equals(
    masked_test["match_id"]
):
    raise ValueError("Original data alignment failed.")

if not masked_test["match_id"].is_unique:
    raise ValueError("Duplicate match_id detected.")

for col in mask.columns:
    mask[col] = (
        mask[col]
        .fillna(False)
        .astype(bool)
    )


def get_mask(feature):
    if feature not in mask.columns:
        return np.zeros(len(mask), dtype=bool)

    return mask[feature].to_numpy(dtype=bool)


print(f"Test rows: {len(masked_test):,}")
print("Original data aligned successfully.")


# ============================================================
# 2. RANGE CONSTRAINT CORRECTION
# ============================================================

def correct_range(values, masked):

    """
    Correct min <= mean <= max.

    Only masked values are allowed to change.
    Unmasked values remain untouched.
    """

    values = np.asarray(values, dtype=float).copy()

    masked = np.asarray(masked, dtype=bool)

    minimum, mean, maximum = values

    mask_min, mask_mean, mask_max = masked

    # All three values were imputed.
    if mask_min and mask_mean and mask_max:

        values = np.sort(values)

    # Only min and mean were imputed.
    elif mask_min and mask_mean and not mask_max:

        pair = np.sort(values[:2])

        values[0] = min(pair[0], maximum)
        values[1] = min(pair[1], maximum)

    # Only mean and max were imputed.
    elif not mask_min and mask_mean and mask_max:

        pair = np.sort(values[1:])

        values[1] = max(pair[0], minimum)
        values[2] = max(pair[1], minimum)

    # Min and max were imputed.
    elif mask_min and not mask_mean and mask_max:

        values[0] = min(minimum, mean)
        values[2] = max(maximum, mean)

    # Only min was imputed.
    elif mask_min:

        values[0] = min(minimum, mean)

    # Only mean was imputed.
    elif mask_mean:

        values[1] = np.clip(mean, minimum, maximum)

    # Only max was imputed.
    elif mask_max:

        values[2] = max(maximum, mean)

    # No values were masked.
    else:

        if not (
            values[0] <= values[1] + TOL
            and values[1] <= values[2] + TOL
        ):
            raise ValueError(
                "An unmasked original triplet violates constraints."
            )

    return values


# ============================================================
# 3. PROCESS EACH IMPUTATION METHOD
# ============================================================

summary = []

for method in METHODS:

    print("\n" + "-" * 72)
    print(f"PROCESSING: {method.upper()}")
    print("-" * 72)

    input_path = (
        INPUT_DIR
        / f"{method}_test_corrected.parquet"
    )

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    df = pd.read_parquet(input_path)

    if not df["match_id"].equals(
        masked_test["match_id"]
    ):
        raise ValueError(
            f"{method}: match_id alignment error."
        )

    df = df.copy()

    range_corrections = 0

    # --------------------------------------------------------
    # A. MIN / MEAN / MAX
    # --------------------------------------------------------

    for outcome in OUTCOMES:

        cmin = f"{outcome}_min"
        cmean = f"{outcome}_mean"
        cmax = f"{outcome}_max"

        min_mask = get_mask(cmin)
        mean_mask = get_mask(cmean)
        max_mask = get_mask(cmax)

        for i in range(len(df)):

            values = [
                df.at[i, cmin],
                df.at[i, cmean],
                df.at[i, cmax]
            ]

            masked_flags = [
                min_mask[i],
                mean_mask[i],
                max_mask[i]
            ]

            old_values = np.asarray(
                values,
                dtype=float
            )

            new_values = correct_range(
                old_values,
                masked_flags
            )

            changed = not np.allclose(
                old_values,
                new_values,
                rtol=0,
                atol=TOL
            )

            if changed:

                range_corrections += 1

                if min_mask[i]:
                    df.at[i, cmin] = new_values[0]

                if mean_mask[i]:
                    df.at[i, cmean] = new_values[1]

                if max_mask[i]:
                    df.at[i, cmax] = new_values[2]

    # --------------------------------------------------------
    # B. STANDARD DEVIATION
    # --------------------------------------------------------

    std_corrections = 0

    for outcome in OUTCOMES:

        col = f"{outcome}_std"

        col_mask = get_mask(col)

        for i in range(len(df)):

            value = df.at[i, col]

            if col_mask[i] and value < 0:

                df.at[i, col] = 0.0

                std_corrections += 1

    # --------------------------------------------------------
    # C. POSITIVE ODDS
    # --------------------------------------------------------

    odds_columns = [
        "home_last",
        "home_mean",
        "home_min",
        "home_max",
        "draw_last",
        "draw_mean",
        "draw_min",
        "draw_max",
        "away_last",
        "away_mean",
        "away_min",
        "away_max",
        "home_open",
        "draw_open",
        "away_open"
    ]

    odds_corrections = 0

    for col in odds_columns:

        col_mask = get_mask(col)

        for i in range(len(df)):

            value = df.at[i, col]

            if col_mask[i] and value <= 0:

                df.at[i, col] = 0.01

                odds_corrections += 1

    # --------------------------------------------------------
    # D. ODDS RECORD COUNT
    # --------------------------------------------------------

    count_corrections = 0

    count_mask = get_mask("odds_record_count")

    for i in range(len(df)):

        value = df.at[i, "odds_record_count"]

        if count_mask[i]:

            corrected = max(1, int(round(value)))

            if corrected != value:

                count_corrections += 1

            df.at[i, "odds_record_count"] = corrected

    # --------------------------------------------------------
    # E. RECONSTRUCT DERIVED NUMERIC FEATURES
    # --------------------------------------------------------

    derived_numeric = [
        ("home", "home_open"),
        ("draw", "draw_open"),
        ("away", "away_open")
    ]

    derived_corrections = 0

    for outcome, open_col in derived_numeric:

        last_col = f"{outcome}_last"

        change_col = f"{outcome}_change"

        pct_col = f"{outcome}_change_pct"

        for i in range(len(df)):

            last_value = df.at[i, last_col]

            open_value = df.at[i, open_col]

            new_change = last_value - open_value

            new_pct = (
                new_change / open_value
            ) * 100

            if not np.isclose(
                df.at[i, change_col],
                new_change,
                atol=TOL
            ):
                if get_mask(change_col)[i]:
                    df.at[i, change_col] = new_change
                    derived_corrections += 1

            if not np.isclose(
                df.at[i, pct_col],
                new_pct,
                atol=TOL
            ):
                if get_mask(pct_col)[i]:
                    df.at[i, pct_col] = new_pct
                    derived_corrections += 1

    # --------------------------------------------------------
    # F. FINAL VALIDATION
    # --------------------------------------------------------

    # Preserve all observed predictors exactly, independent of the
    # domain-specific corrections above.
    before_observed_restore = df.copy()
    df = restore_unmasked_features(df, original_test, mask)
    masked_restore_changes = count_masked_changes(
        before_observed_restore, df, mask
    )
    if masked_restore_changes != 0:
        raise ValueError(
            f"{method}: observed-value restoration changed "
            f"{masked_restore_changes} imputed cells."
        )
    changed_unmasked = count_unmasked_changes(df, original_test, mask)
    if changed_unmasked != 0:
        raise ValueError(
            f"{method}: {changed_unmasked} unmasked test cells changed."
        )

    range_violations = 0

    for outcome in OUTCOMES:

        cmin = f"{outcome}_min"
        cmean = f"{outcome}_mean"
        cmax = f"{outcome}_max"

        invalid = (
            (df[cmin] > df[cmean] + TOL)
            |
            (df[cmean] > df[cmax] + TOL)
        )

        range_violations += int(invalid.sum())

    negative_std = sum(
        int((df[f"{outcome}_std"] < 0).sum())
        for outcome in OUTCOMES
    )

    nonpositive_odds = sum(
        int((df[col] <= 0).sum())
        for col in odds_columns
    )

    invalid_count = (
        df["odds_record_count"].isna()
        | (df["odds_record_count"] < 1)
        | (
            np.abs(
                df["odds_record_count"]
                - df["odds_record_count"].round()
            ) > TOL
        )
    )

    missing_values = int(
        df.drop(
            columns=[
                "bookmaker",
                "match_id",
                "first_odds_time",
                "last_odds_time",
                "kickoff_utc",
                "prediction_time",
                "target"
            ],
            errors="ignore"
        ).isna().sum().sum()
    )

    # --------------------------------------------------------
    # G. SAVE FINAL DATA
    # --------------------------------------------------------

    output_path = (
        OUTPUT_DIR
        / f"{method}_test_candidate.parquet"
    )

    df.to_parquet(
        output_path,
        index=False
    )

    summary.append({

        "method": method.upper(),

        "range_corrections": range_corrections,

        "std_corrections": std_corrections,

        "odds_corrections": odds_corrections,

        "count_corrections": count_corrections,

        "derived_corrections": derived_corrections,

        "remaining_range_violations": range_violations,

        "remaining_negative_std": negative_std,

        "remaining_nonpositive_odds": nonpositive_odds,

        "remaining_invalid_count": int(invalid_count.sum()),

        "remaining_missing_values": missing_values,

        "changed_unmasked_values": changed_unmasked,

        "masked_values_changed_during_restore": masked_restore_changes

    })

    print(f"Range corrections: {range_corrections}")
    print(f"Std corrections: {std_corrections}")
    print(f"Odds corrections: {odds_corrections}")
    print(f"Count corrections: {count_corrections}")
    print(f"Derived corrections: {derived_corrections}")
    print(f"Remaining range violations: {range_violations}")
    print(f"Remaining negative std: {negative_std}")
    print(f"Remaining nonpositive odds: {nonpositive_odds}")
    print(f"Remaining invalid count: {int(invalid_count.sum())}")
    print(f"Remaining missing values: {missing_values}")
    print(f"Changed unmasked values: {changed_unmasked}")
    print(f"Saved: {output_path}")


# ============================================================
# 4. SAVE SUMMARY
# ============================================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "constraint_correction_summary_candidate.csv",
    index=False
)

print("\n" + "=" * 72)
print("FINAL CORRECTION SUMMARY")
print("=" * 72)

print(summary_df.to_string(index=False))

print("\nOutput directory:", OUTPUT_DIR)

print("\nSTEP 6.5 COMPLETED.")
