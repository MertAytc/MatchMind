import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer


# ============================================================
# STEP 7.1 - CLASSIFICATION DATASET PREPARATION
# Bookmaker: Bet365
# ============================================================

BASE = Path("data")

INPUT_DIR = BASE / "imputation_final" / "bet365"

OUTPUT_DIR = BASE / "classification_data" / "bet365"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ["mean", "knn", "iterative"]


# ------------------------------------------------------------
# 1. FEATURE DEFINITIONS
# ------------------------------------------------------------

NUMERIC_FEATURES = [
    "home_last",
    "home_mean",
    "home_std",
    "home_min",
    "home_max",

    "draw_last",
    "draw_mean",
    "draw_std",
    "draw_min",
    "draw_max",

    "away_last",
    "away_mean",
    "away_std",
    "away_min",
    "away_max",

    "odds_record_count",

    "home_open",
    "draw_open",
    "away_open",

    "home_change",
    "home_change_pct",

    "draw_change",
    "draw_change_pct",

    "away_change",
    "away_change_pct"
]


CATEGORICAL_FEATURES = [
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


ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET = "target"

EXPECTED_CLASSES = {
    "Home Win",
    "Draw",
    "Away Win"
}


# ------------------------------------------------------------
# 2. ENCODER
# ------------------------------------------------------------

try:
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

except TypeError:
    # Compatibility with older scikit-learn versions
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse=False
    )


def create_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                encoder,
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )


# ------------------------------------------------------------
# 3. VALIDATION FUNCTION
# ------------------------------------------------------------

def validate_dataset(df, name):

    print(f"\nValidating {name}...")

    required_columns = ALL_FEATURES + [TARGET, "match_id"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{name} missing columns: {missing_columns}"
        )

    if not df["match_id"].is_unique:
        raise ValueError(
            f"{name} contains duplicate match_id values."
        )

    if df[TARGET].isna().any():
        raise ValueError(
            f"{name} contains missing target values."
        )

    if df[ALL_FEATURES].isna().any().any():
        raise ValueError(
            f"{name} contains missing predictor values."
        )

    numeric_values = df[NUMERIC_FEATURES].to_numpy(
        dtype=float
    )

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            f"{name} contains infinite numeric values."
        )

    observed_classes = set(df[TARGET].unique())

    if observed_classes != EXPECTED_CLASSES:
        raise ValueError(
            f"{name} has unexpected target classes: "
            f"{observed_classes}"
        )

    print("Validation passed.")


# ------------------------------------------------------------
# 4. PROCESS EACH IMPUTATION METHOD
# ------------------------------------------------------------

summary = []

print("=" * 75)
print("STEP 7.1 - CLASSIFICATION DATASET PREPARATION")
print("=" * 75)


for method in METHODS:

    print("\n" + "=" * 75)
    print(f"METHOD: {method.upper()}")
    print("=" * 75)

    # --------------------------------------------------------
    # LOAD FINAL TRAIN AND TEST DATA
    # --------------------------------------------------------

    train_path = (
        INPUT_DIR / f"{method}_train_final.parquet"
    )

    test_path = (
        INPUT_DIR / f"{method}_test_final.parquet"
    )

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    print(f"Train shape: {train_df.shape}")
    print(f"Test shape:  {test_df.shape}")

    # --------------------------------------------------------
    # VALIDATE
    # --------------------------------------------------------

    validate_dataset(
        train_df,
        f"{method.upper()} TRAIN"
    )

    validate_dataset(
        test_df,
        f"{method.upper()} TEST"
    )

    # --------------------------------------------------------
    # CHECK TRAIN / TEST SEPARATION
    # --------------------------------------------------------

    train_ids = set(train_df["match_id"])
    test_ids = set(test_df["match_id"])

    overlap = train_ids.intersection(test_ids)

    if overlap:
        raise ValueError(
            f"{method}: Train/test match_id overlap detected."
        )

    print("Train/test match_id overlap: 0")

    # --------------------------------------------------------
    # PREPARE X AND Y
    # --------------------------------------------------------

    X_train = train_df[ALL_FEATURES].copy()
    X_test = test_df[ALL_FEATURES].copy()

    y_train = train_df[TARGET].copy()
    y_test = test_df[TARGET].copy()

    # Explicit categorical conversion
    for col in CATEGORICAL_FEATURES:

        X_train[col] = X_train[col].astype(str)
        X_test[col] = X_test[col].astype(str)

    # --------------------------------------------------------
    # FIT PREPROCESSOR ON TRAIN ONLY
    # --------------------------------------------------------

    preprocessor = create_preprocessor()

    X_train_transformed = preprocessor.fit_transform(
        X_train
    )

    X_test_transformed = preprocessor.transform(
        X_test
    )

    # --------------------------------------------------------
    # FEATURE NAMES
    # --------------------------------------------------------

    feature_names = preprocessor.get_feature_names_out()

    X_train_final = pd.DataFrame(
        X_train_transformed,
        columns=feature_names
    )

    X_test_final = pd.DataFrame(
        X_test_transformed,
        columns=feature_names
    )

    # Reset indexes
    X_train_final.reset_index(drop=True, inplace=True)
    X_test_final.reset_index(drop=True, inplace=True)

    y_train_final = y_train.reset_index(drop=True).to_frame()
    y_test_final = y_test.reset_index(drop=True).to_frame()

    # --------------------------------------------------------
    # CHECK TRANSFORMED DATA
    # --------------------------------------------------------

    if X_train_final.isna().any().any():
        raise ValueError(
            f"{method}: NaN found after preprocessing."
        )

    if X_test_final.isna().any().any():
        raise ValueError(
            f"{method}: NaN found in transformed test data."
        )

    if not np.isfinite(
        X_train_final.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{method}: Infinite value in transformed train."
        )

    if not np.isfinite(
        X_test_final.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{method}: Infinite value in transformed test."
        )

    if list(X_train_final.columns) != list(X_test_final.columns):
        raise ValueError(
            f"{method}: Train/test feature columns do not match."
        )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    method_dir = OUTPUT_DIR / method
    method_dir.mkdir(parents=True, exist_ok=True)

    X_train_final.to_parquet(
        method_dir / "X_train.parquet",
        index=False
    )

    X_test_final.to_parquet(
        method_dir / "X_test.parquet",
        index=False
    )

    y_train_final.to_parquet(
        method_dir / "y_train.parquet",
        index=False
    )

    y_test_final.to_parquet(
        method_dir / "y_test.parquet",
        index=False
    )

    # Save fitted preprocessing pipeline
    joblib.dump(
        preprocessor,
        method_dir / "preprocessor.joblib"
    )

    # Save transformed feature names
    pd.DataFrame({
        "feature_name": feature_names
    }).to_csv(
        method_dir / "feature_names.csv",
        index=False
    )

    # --------------------------------------------------------
    # CLASS DISTRIBUTION
    # --------------------------------------------------------

    train_distribution = (
        y_train.value_counts(normalize=True) * 100
    )

    test_distribution = (
        y_test.value_counts(normalize=True) * 100
    )

    print("\nTarget distribution:")

    for class_name in [
        "Home Win",
        "Draw",
        "Away Win"
    ]:

        print(
            f"{class_name:12s} | "
            f"Train: {train_distribution.get(class_name, 0):.2f}% | "
            f"Test: {test_distribution.get(class_name, 0):.2f}%"
        )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary.append({

        "method": method.upper(),

        "train_rows": len(X_train_final),

        "test_rows": len(X_test_final),

        "original_numeric_features": len(NUMERIC_FEATURES),

        "original_categorical_features": len(CATEGORICAL_FEATURES),

        "features_after_encoding": X_train_final.shape[1],

        "train_missing_values": int(
            X_train_final.isna().sum().sum()
        ),

        "test_missing_values": int(
            X_test_final.isna().sum().sum()
        ),

        "train_test_overlap": len(overlap),

        "train_classes": y_train.nunique(),

        "test_classes": y_test.nunique()

    })

    print("\nTransformed train shape:", X_train_final.shape)
    print("Transformed test shape:", X_test_final.shape)

    print(f"Saved outputs to: {method_dir}")


# ------------------------------------------------------------
# 5. SAVE GLOBAL SUMMARY
# ------------------------------------------------------------

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "classification_preparation_summary.csv",
    index=False
)

print("\n" + "=" * 75)
print("CLASSIFICATION PREPARATION SUMMARY")
print("=" * 75)

print(summary_df.to_string(index=False))

print("\nAll three datasets prepared successfully.")

print("Output directory:", OUTPUT_DIR)

print("\nSTEP 7.1 COMPLETED.")