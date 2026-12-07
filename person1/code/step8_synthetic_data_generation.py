
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import sdv

from pathlib import Path

from sdv.metadata import Metadata
from sdv.single_table import CTGANSynthesizer

from imblearn.over_sampling import SMOTENC

from scipy.stats import ks_2samp, wasserstein_distance

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

BASE_DIR = Path("data/imputation_final/bet365")
OUTPUT_DIR = Path("data/synthetic_data/bet365")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("SDV version:", sdv.__version__)

if sdv.__version__ != "2.2.0":
    raise RuntimeError(
        f"This script expects SDV 2.2.0, found {sdv.__version__}"
    )


# ============================================================
# 1. FEATURE DEFINITIONS
# ============================================================

NUMERIC_COLS = [
    "home_last", "home_mean", "home_std",
    "home_min", "home_max",

    "draw_last", "draw_mean", "draw_std",
    "draw_min", "draw_max",

    "away_last", "away_mean", "away_std",
    "away_min", "away_max",

    "odds_record_count",

    "home_open", "draw_open", "away_open",

    "home_change", "home_change_pct",
    "draw_change", "draw_change_pct",
    "away_change", "away_change_pct"
]

CATEGORICAL_COLS = [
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

FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS

TARGET_COL = "target"

CLASS_LABELS = [
    "Home Win",
    "Draw",
    "Away Win"
]

REQUIRED_COLS = FEATURE_COLS + [TARGET_COL]


# ============================================================
# 2. LOAD REAL DATA
# ============================================================

print("\n" + "=" * 75)
print("LOADING REAL DATA")
print("=" * 75)

train_path = BASE_DIR / "iterative_train_final.parquet"
test_path = BASE_DIR / "iterative_test_final.parquet"

if not train_path.exists():
    raise FileNotFoundError(train_path)

if not test_path.exists():
    raise FileNotFoundError(test_path)

real_train = pd.read_parquet(train_path)
real_test = pd.read_parquet(test_path)

print("Train shape:", real_train.shape)
print("Test shape:", real_test.shape)

missing_train_cols = [
    col for col in REQUIRED_COLS
    if col not in real_train.columns
]

missing_test_cols = [
    col for col in REQUIRED_COLS
    if col not in real_test.columns
]

if missing_train_cols:
    raise ValueError(
        f"Missing train columns: {missing_train_cols}"
    )

if missing_test_cols:
    raise ValueError(
        f"Missing test columns: {missing_test_cols}"
    )

real_train = real_train[REQUIRED_COLS].copy()
real_test = real_test[REQUIRED_COLS].copy()

if real_train.isna().any().any():
    raise ValueError("Training data contains missing values.")

if real_test.isna().any().any():
    raise ValueError("Test data contains missing values.")

for col in NUMERIC_COLS:
    real_train[col] = pd.to_numeric(
        real_train[col],
        errors="raise"
    )

    real_test[col] = pd.to_numeric(
        real_test[col],
        errors="raise"
    )

for col in CATEGORICAL_COLS + [TARGET_COL]:
    real_train[col] = real_train[col].astype(str)
    real_test[col] = real_test[col].astype(str)

if set(real_train[TARGET_COL].unique()) != set(CLASS_LABELS):
    raise ValueError(
        "Training target classes do not match expected classes."
    )

if not set(real_test[TARGET_COL].unique()).issubset(set(CLASS_LABELS)):
    raise ValueError(
        "Test data contains unexpected target classes."
    )

print("\nTraining target distribution:")
print(real_train[TARGET_COL].value_counts())


# ============================================================
# 3. SMOTENC
# ============================================================

print("\n" + "=" * 75)
print("METHOD 1 - SMOTENC")
print("=" * 75)

X_real = real_train[FEATURE_COLS].copy()
y_real = real_train[TARGET_COL].copy()

categorical_indices = [
    X_real.columns.get_loc(col)
    for col in CATEGORICAL_COLS
]

smote = SMOTENC(
    categorical_features=categorical_indices,
    sampling_strategy="not majority",
    random_state=RANDOM_STATE,
    k_neighbors=5
)

X_resampled, y_resampled = smote.fit_resample(
    X_real,
    y_real
)

X_resampled = pd.DataFrame(
    X_resampled,
    columns=FEATURE_COLS
)

y_resampled = pd.Series(
    y_resampled,
    name=TARGET_COL
)

smote_augmented = X_resampled.copy()
smote_augmented[TARGET_COL] = y_resampled.values

# SMOTENC preserves original observations first,
# then appends generated observations.
smote_synthetic = smote_augmented.iloc[
    len(real_train):
].copy()

smote_augmented.to_parquet(
    OUTPUT_DIR / "smotenc_augmented_train.parquet",
    index=False
)

smote_synthetic.to_parquet(
    OUTPUT_DIR / "smotenc_synthetic_only.parquet",
    index=False
)

print("Original rows:", len(real_train))
print("Augmented rows:", len(smote_augmented))
print("Generated rows:", len(smote_synthetic))

print("\nSMOTENC target distribution:")
print(smote_augmented[TARGET_COL].value_counts())


# ============================================================
# 4. CTGAN - SDV 2.2.0
# ============================================================

print("\n" + "=" * 75)
print("METHOD 2 - CTGAN")
print("=" * 75)

ctgan_train = real_train.copy()

print("\nDetecting metadata...")

# SDV 2.2.0 metadata detection.
# The result is a Metadata object containing one table.

metadata = Metadata.detect_from_dataframes(
    data={
        "bet365": ctgan_train
    }
)

# Explicit categorical column definitions.
for col in CATEGORICAL_COLS + [TARGET_COL]:

    metadata.update_column(
        table_name="bet365",
        column_name=col,
        sdtype="categorical"
    )

print("Metadata detected successfully.")

print("\nMetadata:")
print(metadata)

print("\nInitializing CTGAN...")

synthesizer = CTGANSynthesizer(
    metadata=metadata,
    epochs=50,
    batch_size=500,
    verbose=True,
    enforce_min_max_values=True,
    enforce_rounding=True,
    enable_gpu=True
)

print("\nTraining CTGAN...")
print("This process may take some time.")

# IMPORTANT:
# SDV 2.2.0 expects a dictionary containing
# exactly one table name mapped to a DataFrame.

synthesizer.fit(
    {
        "bet365": ctgan_train
    }
)

print("\nCTGAN training completed successfully.")

# Save trained model.
synthesizer.save(
    str(OUTPUT_DIR / "ctgan_model.pkl")
)

print("\nGenerating synthetic samples...")

# CTGANSynthesizer returns a DataFrame for single-table sampling.
ctgan_synthetic = synthesizer.sample(
    num_rows=len(real_train)
)

ctgan_synthetic = ctgan_synthetic[
    REQUIRED_COLS
].copy()

for col in NUMERIC_COLS:
    ctgan_synthetic[col] = pd.to_numeric(
        ctgan_synthetic[col],
        errors="coerce"
    )

for col in CATEGORICAL_COLS + [TARGET_COL]:
    ctgan_synthetic[col] = ctgan_synthetic[col].astype(str)

if ctgan_synthetic.isna().any().any():
    raise ValueError(
        "CTGAN generated missing values."
    )

ctgan_synthetic.to_parquet(
    OUTPUT_DIR / "ctgan_synthetic.parquet",
    index=False
)

print("\nCTGAN synthetic shape:", ctgan_synthetic.shape)

print("\nCTGAN target distribution:")
print(ctgan_synthetic[TARGET_COL].value_counts())


# ============================================================
# 5. NUMERIC FIDELITY
# KS STATISTIC AND WASSERSTEIN DISTANCE
# ============================================================

print("\n" + "=" * 75)
print("NUMERIC FIDELITY EVALUATION")
print("=" * 75)


def calculate_numeric_metrics(
    real_data,
    synthetic_data,
    method_name
):

    rows = []

    for class_name in CLASS_LABELS:

        real_class = real_data[
            real_data[TARGET_COL] == class_name
        ]

        synthetic_class = synthetic_data[
            synthetic_data[TARGET_COL] == class_name
        ]

        if len(real_class) < 2 or len(synthetic_class) < 2:
            continue

        for col in NUMERIC_COLS:

            real_values = real_class[col].dropna().values
            synthetic_values = synthetic_class[col].dropna().values

            if len(real_values) < 2 or len(synthetic_values) < 2:
                continue

            ks_stat = ks_2samp(
                real_values,
                synthetic_values
            ).statistic

            wasserstein = wasserstein_distance(
                real_values,
                synthetic_values
            )

            rows.append({
                "method": method_name,
                "class": class_name,
                "feature": col,
                "ks_statistic": ks_stat,
                "wasserstein_distance": wasserstein
            })

    return pd.DataFrame(rows)


# ============================================================
# 6. CATEGORICAL FIDELITY
# TOTAL VARIATION DISTANCE
# ============================================================

def calculate_categorical_metrics(
    real_data,
    synthetic_data,
    method_name
):

    rows = []

    for class_name in CLASS_LABELS:

        real_class = real_data[
            real_data[TARGET_COL] == class_name
        ]

        synthetic_class = synthetic_data[
            synthetic_data[TARGET_COL] == class_name
        ]

        if len(real_class) == 0 or len(synthetic_class) == 0:
            continue

        for col in CATEGORICAL_COLS:

            real_dist = real_class[col].value_counts(
                normalize=True
            )

            synthetic_dist = synthetic_class[col].value_counts(
                normalize=True
            )

            categories = (
                set(real_dist.index)
                | set(synthetic_dist.index)
            )

            tvd = 0.5 * sum(
                abs(
                    real_dist.get(category, 0)
                    - synthetic_dist.get(category, 0)
                )
                for category in categories
            )

            rows.append({
                "method": method_name,
                "class": class_name,
                "feature": col,
                "total_variation_distance": tvd
            })

    return pd.DataFrame(rows)


# ============================================================
# 7. CORRELATION SIMILARITY
# ============================================================

def calculate_correlation_similarity(
    real_data,
    synthetic_data,
    method_name
):

    real_corr = (
        real_data[NUMERIC_COLS]
        .corr()
        .fillna(0)
    )

    synthetic_corr = (
        synthetic_data[NUMERIC_COLS]
        .corr()
        .fillna(0)
    )

    difference = abs(
        real_corr - synthetic_corr
    )

    upper_values = difference.values[
        np.triu_indices_from(
            difference.values,
            k=1
        )
    ]

    mean_difference = upper_values.mean()
    similarity = 1 - mean_difference

    difference.to_csv(
        OUTPUT_DIR /
        f"{method_name.lower()}_correlation_difference.csv"
    )

    return {
        "method": method_name,
        "mean_absolute_correlation_difference": mean_difference,
        "correlation_similarity": similarity
    }


# ============================================================
# 8. RUN FIDELITY EVALUATION
# ============================================================

print("\n" + "=" * 75)
print("RUNNING FIDELITY EVALUATION")
print("=" * 75)

synthetic_datasets = {
    "SMOTENC": smote_synthetic,
    "CTGAN": ctgan_synthetic
}

numeric_results = []
categorical_results = []
correlation_results = []

for method_name, synthetic_data in synthetic_datasets.items():

    print(f"\nEvaluating {method_name}...")

    numeric_df = calculate_numeric_metrics(
        real_train,
        synthetic_data,
        method_name
    )

    categorical_df = calculate_categorical_metrics(
        real_train,
        synthetic_data,
        method_name
    )

    correlation_result = calculate_correlation_similarity(
        real_train,
        synthetic_data,
        method_name
    )

    numeric_results.append(numeric_df)
    categorical_results.append(categorical_df)
    correlation_results.append(correlation_result)


numeric_results_df = pd.concat(
    numeric_results,
    ignore_index=True
)

categorical_results_df = pd.concat(
    categorical_results,
    ignore_index=True
)

correlation_results_df = pd.DataFrame(
    correlation_results
)

numeric_results_df.to_csv(
    OUTPUT_DIR / "numeric_fidelity_metrics.csv",
    index=False
)

categorical_results_df.to_csv(
    OUTPUT_DIR / "categorical_fidelity_metrics.csv",
    index=False
)

correlation_results_df.to_csv(
    OUTPUT_DIR / "correlation_similarity.csv",
    index=False
)

numeric_summary = (
    numeric_results_df
    .groupby("method")
    .agg(
        mean_ks=("ks_statistic", "mean"),
        mean_wasserstein=("wasserstein_distance", "mean")
    )
    .reset_index()
)

numeric_summary.to_csv(
    OUTPUT_DIR / "numeric_fidelity_summary.csv",
    index=False
)

categorical_summary = (
    categorical_results_df
    .groupby("method")["total_variation_distance"]
    .mean()
    .reset_index(name="mean_tvd")
)

categorical_summary.to_csv(
    OUTPUT_DIR / "categorical_fidelity_summary.csv",
    index=False
)


# ============================================================
# 9. TSTR / TRTR UTILITY EVALUATION
# ============================================================

print("\n" + "=" * 75)
print("TSTR / TRTR UTILITY EVALUATION")
print("=" * 75)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            NUMERIC_COLS
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL_COLS
        )
    ]
)

# Fit preprocessing ONLY on real training data.
X_real_train = preprocessor.fit_transform(
    real_train[FEATURE_COLS]
)

X_real_test = preprocessor.transform(
    real_test[FEATURE_COLS]
)

y_real_train = real_train[TARGET_COL]
y_real_test = real_test[TARGET_COL]


def evaluate_utility(
    X_train,
    y_train,
    X_test,
    y_test,
    method_name
):

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(X_test)

    return {
        "method": method_name,

        "accuracy": accuracy_score(
            y_test,
            predictions
        ),

        "precision_macro": precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )
    }


utility_results = []


# ------------------------------------------------------------
# TRTR: Train on Real, Test on Real
# ------------------------------------------------------------

print("\nRunning TRTR...")

trtr_result = evaluate_utility(
    X_real_train,
    y_real_train,
    X_real_test,
    y_real_test,
    "TRTR_Real_Train"
)

utility_results.append(trtr_result)


# ------------------------------------------------------------
# SMOTENC: Train on Augmented Data, Test on Real
# ------------------------------------------------------------

print("\nRunning SMOTENC augmented evaluation...")

X_smote = preprocessor.transform(
    smote_augmented[FEATURE_COLS]
)

y_smote = smote_augmented[TARGET_COL]

smote_result = evaluate_utility(
    X_smote,
    y_smote,
    X_real_test,
    y_real_test,
    "SMOTENC_Augmented"
)

utility_results.append(smote_result)


# ------------------------------------------------------------
# CTGAN TSTR: Train on Synthetic, Test on Real
# ------------------------------------------------------------

print("\nRunning CTGAN TSTR...")

X_ctgan = preprocessor.transform(
    ctgan_synthetic[FEATURE_COLS]
)

y_ctgan = ctgan_synthetic[TARGET_COL]

ctgan_result = evaluate_utility(
    X_ctgan,
    y_ctgan,
    X_real_test,
    y_real_test,
    "CTGAN_TSTR"
)

utility_results.append(ctgan_result)


utility_results_df = pd.DataFrame(
    utility_results
)

utility_results_df.to_csv(
    OUTPUT_DIR / "tstr_trtr_utility_results.csv",
    index=False
)


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("SYNTHETIC DATA QUALITY SUMMARY")
print("=" * 75)

print("\nNumeric fidelity:")
print(numeric_summary.to_string(index=False))

print("\nCategorical fidelity:")
print(categorical_summary.to_string(index=False))

print("\nCorrelation similarity:")
print(correlation_results_df.to_string(index=False))

print("\nTSTR / TRTR results:")
print(utility_results_df.to_string(index=False))


# ============================================================
# 11. OUTPUT FILES
# ============================================================

print("\n" + "=" * 75)
print("OUTPUT FILES")
print("=" * 75)

for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)

print("\nOutput directory:")
print(OUTPUT_DIR.resolve())

print("\nSTEP 8 COMPLETED SUCCESSFULLY.")
