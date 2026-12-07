import pandas as pd
import numpy as np
from pathlib import Path
from phase3_data_integrity import count_masked_changes, count_unmasked_changes, restore_unmasked_features

# ============================================================
# STEP 6.7 - TRAINING DATA CORRECTION
# Bet365
# ============================================================

BASE = Path("data")

SPLIT_DIR = BASE / "train_test_split"
ORIGINAL_DIR = BASE / "model_a_categorical"
INPUT_DIR = BASE / "imputation_results" / "bet365"

OUTPUT_DIR = BASE / "imputation_phase3_candidate_v2" / "bet365"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ["mean", "knn", "iterative"]
OUTCOMES = ["home", "draw", "away"]
TOL = 1e-9

print("=" * 70)
print("STEP 6.7 - TRAINING DATA CORRECTION")
print("=" * 70)


# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

masked_train = pd.read_parquet(
    SPLIT_DIR / "bet365_train.parquet"
)

mask = pd.read_parquet(
    SPLIT_DIR / "bet365_train_mask.parquet"
)

original = pd.read_parquet(
    ORIGINAL_DIR / "bet365_features.parquet"
)

if len(masked_train) != len(mask):
    raise ValueError("Train and mask row counts do not match.")

if not masked_train["match_id"].is_unique:
    raise ValueError("Duplicate match_id in training data.")

original_train = (
    original.set_index("match_id")
    .loc[masked_train["match_id"]]
    .reset_index()
)

if not original_train["match_id"].equals(
    masked_train["match_id"]
):
    raise ValueError("Original training alignment failed.")

for col in mask.columns:
    mask[col] = mask[col].fillna(False).astype(bool)


def get_mask(feature):
    if feature not in mask.columns:
        return np.zeros(len(mask), dtype=bool)

    return mask[feature].to_numpy(dtype=bool)


print(f"Training rows: {len(masked_train):,}")
print("Original training data aligned by match_id.")


# ------------------------------------------------------------
# 2. RANGE CORRECTION FUNCTION
# ------------------------------------------------------------

def correct_range(values, masked):

    values = np.asarray(values, dtype=float).copy()
    masked = np.asarray(masked, dtype=bool)

    minimum, mean, maximum = values
    mask_min, mask_mean, mask_max = masked

    if mask_min and mask_mean and mask_max:

        values = np.sort(values)

    elif mask_min and mask_mean and not mask_max:

        pair = np.sort(values[:2])

        values[0] = min(pair[0], maximum)
        values[1] = min(pair[1], maximum)

    elif not mask_min and mask_mean and mask_max:

        pair = np.sort(values[1:])

        values[1] = max(pair[0], minimum)
        values[2] = max(pair[1], minimum)

    elif mask_min and not mask_mean and mask_max:

        values[0] = min(minimum, mean)
        values[2] = max(maximum, mean)

    elif mask_min:

        values[0] = min(minimum, mean)

    elif mask_mean:

        values[1] = np.clip(mean, minimum, maximum)

    elif mask_max:

        values[2] = max(maximum, mean)

    else:

        if not (
            values[0] <= values[1] + TOL
            and values[1] <= values[2] + TOL
        ):
            raise ValueError(
                "Unmasked original triplet violates constraints."
            )

    return values


# ------------------------------------------------------------
# 3. PROCESS METHODS
# ------------------------------------------------------------

summary = []

for method in METHODS:

    print("\n" + "-" * 70)
    print(f"PROCESSING: {method.upper()}")
    print("-" * 70)

    input_path = (
        INPUT_DIR / f"{method}_train.parquet"
    )

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    df = pd.read_parquet(input_path).copy()

    if not df["match_id"].equals(
        masked_train["match_id"]
    ):
        raise ValueError(
            f"{method}: match_id alignment error."
        )

    range_corrections = 0
    std_corrections = 0
    odds_corrections = 0
    count_corrections = 0
    derived_corrections = 0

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

            old_values = np.array([
                df.at[i, cmin],
                df.at[i, cmean],
                df.at[i, cmax]
            ], dtype=float)

            new_values = correct_range(
                old_values,
                [
                    min_mask[i],
                    mean_mask[i],
                    max_mask[i]
                ]
            )

            if not np.allclose(
                old_values,
                new_values,
                rtol=0,
                atol=TOL
            ):

                if min_mask[i]:
                    df.at[i, cmin] = new_values[0]

                if mean_mask[i]:
                    df.at[i, cmean] = new_values[1]

                if max_mask[i]:
                    df.at[i, cmax] = new_values[2]

                range_corrections += 1

    # --------------------------------------------------------
    # B. STANDARD DEVIATION
    # --------------------------------------------------------

    for outcome in OUTCOMES:

        col = f"{outcome}_std"
        col_mask = get_mask(col)

        invalid = (
            col_mask
            & (df[col].to_numpy(dtype=float) < 0)
        )

        std_corrections += int(invalid.sum())

        df.loc[invalid, col] = 0.0

    # --------------------------------------------------------
    # C. POSITIVE ODDS
    # --------------------------------------------------------

    odds_columns = [
        "home_last", "home_mean", "home_min", "home_max",
        "draw_last", "draw_mean", "draw_min", "draw_max",
        "away_last", "away_mean", "away_min", "away_max",
        "home_open", "draw_open", "away_open"
    ]

    for col in odds_columns:

        col_mask = get_mask(col)

        invalid = (
            col_mask
            & (df[col].to_numpy(dtype=float) <= 0)
        )

        odds_corrections += int(invalid.sum())

        df.loc[invalid, col] = 0.01

    # --------------------------------------------------------
    # D. ODDS RECORD COUNT
    # --------------------------------------------------------

    count_mask = get_mask("odds_record_count")

    for i in np.flatnonzero(count_mask):

        value = df.at[i, "odds_record_count"]

        corrected = max(1, int(round(value)))

        if corrected != value:
            count_corrections += 1

        df.at[i, "odds_record_count"] = corrected

    # --------------------------------------------------------
    # E. RECONSTRUCT DERIVED FEATURES
    # --------------------------------------------------------

    for outcome in OUTCOMES:

        last_col = f"{outcome}_last"
        open_col = f"{outcome}_open"
        change_col = f"{outcome}_change"
        pct_col = f"{outcome}_change_pct"

        change_mask = get_mask(change_col)
        pct_mask = get_mask(pct_col)

        for i in range(len(df)):

            last_value = df.at[i, last_col]
            open_value = df.at[i, open_col]

            new_change = last_value - open_value
            new_pct = (new_change / open_value) * 100

            if change_mask[i]:

                if not np.isclose(
                    df.at[i, change_col],
                    new_change,
                    atol=TOL
                ):
                    df.at[i, change_col] = new_change
                    derived_corrections += 1

            if pct_mask[i]:

                if not np.isclose(
                    df.at[i, pct_col],
                    new_pct,
                    atol=TOL
                ):
                    df.at[i, pct_col] = new_pct
                    derived_corrections += 1

    # --------------------------------------------------------
    # F. FINAL VALIDATION
    # --------------------------------------------------------

    # Restore all observed predictors exactly from the raw training source.
    # This also removes floating-point round-trip noise from KNN/MICE scaling.
    before_observed_restore = df.copy()
    df = restore_unmasked_features(df, original_train, mask)
    masked_restore_changes = count_masked_changes(
        before_observed_restore, df, mask
    )
    if masked_restore_changes != 0:
        raise ValueError(
            f"{method}: observed-value restoration changed "
            f"{masked_restore_changes} imputed cells."
        )

    range_violations = 0

    for outcome in OUTCOMES:

        invalid = (
            (df[f"{outcome}_min"] >
             df[f"{outcome}_mean"] + TOL)
            |
            (df[f"{outcome}_mean"] >
             df[f"{outcome}_max"] + TOL)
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
                "bookmaker", "match_id",
                "first_odds_time", "last_odds_time",
                "kickoff_utc", "prediction_time", "target"
            ],
            errors="ignore"
        ).isna().sum().sum()
    )

    # --------------------------------------------------------
    # G. VERIFY UNMASKED VALUES WERE NOT CHANGED (EXACT, NaN-AWARE)
    # --------------------------------------------------------
    changed_unmasked = count_unmasked_changes(
        df, original_train, mask
    )
    if changed_unmasked != 0:
        raise ValueError(
            f"{method}: {changed_unmasked} unmasked training cells changed."
        )

    # --------------------------------------------------------
    # H. SAVE
    # --------------------------------------------------------

    output_path = (
        OUTPUT_DIR / f"{method}_train_candidate.parquet"
    )

    df.to_parquet(output_path, index=False)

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


# ------------------------------------------------------------
# 4. SAVE SUMMARY
# ------------------------------------------------------------

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "training_correction_summary_candidate.csv",
    index=False
)

print("\n" + "=" * 70)
print("TRAINING CORRECTION SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))

print("\nOutput directory:", OUTPUT_DIR)

print("\nSTEP 6.7 COMPLETED.")
