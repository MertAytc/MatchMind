
import warnings
warnings.filterwarnings("ignore")

import cloudpickle
import numpy as np
import pandas as pd

from pathlib import Path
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
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42

BASE_DIR = Path("data/imputation_final/bet365")
OUTPUT_DIR = Path("data/synthetic_data/bet365")

MODEL_PATH = OUTPUT_DIR / "ctgan_model.pkl"
SMOTENC_PATH = OUTPUT_DIR / "smotenc_synthetic_only.parquet"
CTGAN_PATH = OUTPUT_DIR / "ctgan_synthetic.parquet"

AUGMENTED_PATH = OUTPUT_DIR / "smotenc_augmented_train.parquet"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
REQUIRED_COLS = FEATURE_COLS + [TARGET_COL]

CLASS_LABELS = ["Home Win", "Draw", "Away Win"]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def load_parquet_checked(path, required_columns=None):
    """Load parquet and validate its required columns."""

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_parquet(path)

    if required_columns is not None:
        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{path.name} is missing columns: {missing}"
            )

        df = df[required_columns].copy()

    return df


def prepare_dataset(df, dataset_name):
    """Ensure numeric and categorical columns have correct types."""

    df = df.copy()

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    for col in CATEGORICAL_COLS + [TARGET_COL]:
        df[col] = df[col].astype("string")

    if df[REQUIRED_COLS].isna().any().any():
        missing_counts = (
            df[REQUIRED_COLS]
            .isna()
            .sum()
        )

        missing_counts = missing_counts[
            missing_counts > 0
        ]

        raise ValueError(
            f"{dataset_name} contains missing/invalid values:\n"
            f"{missing_counts}"
        )

    unexpected_targets = (
        set(df[TARGET_COL].unique())
        - set(CLASS_LABELS)
    )

    if unexpected_targets:
        raise ValueError(
            f"{dataset_name} has unexpected target labels: "
            f"{unexpected_targets}"
        )

    return df


def extract_synthetic_dataframe(sample_result):
    """
    SDV may return a DataFrame or a dictionary of table DataFrames.
    The previous CTGAN run used the table name 'bet365'.
    """

    if isinstance(sample_result, pd.DataFrame):
        return sample_result.copy()

    if isinstance(sample_result, dict):

        if "bet365" in sample_result:
            return sample_result["bet365"].copy()

        if len(sample_result) == 1:
            return next(iter(sample_result.values())).copy()

        raise ValueError(
            "Unexpected CTGAN output tables: "
            f"{list(sample_result.keys())}"
        )

    raise TypeError(
        "Unexpected CTGAN sample output type: "
        f"{type(sample_result)}"
    )


# ============================================================
# 3. CHECK FILES
# ============================================================

print("=" * 70)
print("STEP 8 - REMAINING EVALUATION")
print("=" * 70)

for path in [
    BASE_DIR / "iterative_train_final.parquet",
    BASE_DIR / "iterative_test_final.parquet",
    MODEL_PATH,
    SMOTENC_PATH
]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path.resolve()}"
        )

print("All required files found.")


# ============================================================
# 4. LOAD REAL DATA
# ============================================================

print("\n[1/6] Loading real train and test data...")

real_train = load_parquet_checked(
    BASE_DIR / "iterative_train_final.parquet",
    REQUIRED_COLS
)

real_test = load_parquet_checked(
    BASE_DIR / "iterative_test_final.parquet",
    REQUIRED_COLS
)

real_train = prepare_dataset(real_train, "Real train")
real_test = prepare_dataset(real_test, "Real test")

print("Train shape:", real_train.shape)
print("Test shape:", real_test.shape)

print("\nTrain target distribution:")
print(real_train[TARGET_COL].value_counts())


# ============================================================
# 5. LOAD EXISTING SMOTENC DATA
# ============================================================

print("\n[2/6] Loading existing SMOTENC synthetic data...")

smotenc_synthetic = load_parquet_checked(
    SMOTENC_PATH,
    REQUIRED_COLS
)

smotenc_synthetic = prepare_dataset(
    smotenc_synthetic,
    "SMOTENC synthetic"
)

print("SMOTENC synthetic shape:", smotenc_synthetic.shape)


# ============================================================
# 6. LOAD CTGAN MODEL AND GENERATE SAMPLES
# ============================================================

print("\n[3/6] Loading saved CTGAN model...")

if CTGAN_PATH.exists():

    print("Existing CTGAN synthetic dataset found.")
    print("Using existing synthetic dataset.")

    ctgan_synthetic = load_parquet_checked(
        CTGAN_PATH,
        REQUIRED_COLS
    )

    ctgan_synthetic = prepare_dataset(
        ctgan_synthetic,
        "CTGAN synthetic"
    )

else:

    print("CTGAN synthetic dataset does not exist.")
    print("Loading saved model without retraining...")

    # SDV's save() serializes the fitted model with cloudpickle.
    with open(MODEL_PATH, "rb") as model_file:
        synthesizer = cloudpickle.load(model_file)

    print("Saved CTGAN model loaded successfully.")

    if not hasattr(synthesizer, "sample"):
        raise TypeError(
            "Loaded object does not have a sample() method. "
            f"Object type: {type(synthesizer)}"
        )

    print("Generating CTGAN synthetic rows...")

    sample_result = synthesizer.sample(
        num_rows=len(real_train)
    )

    ctgan_synthetic = extract_synthetic_dataframe(
        sample_result
    )

    missing_columns = [
        col for col in REQUIRED_COLS
        if col not in ctgan_synthetic.columns
    ]

    if missing_columns:
        raise ValueError(
            "CTGAN output is missing columns: "
            f"{missing_columns}"
        )

    ctgan_synthetic = ctgan_synthetic[
        REQUIRED_COLS
    ].copy()

    ctgan_synthetic = prepare_dataset(
        ctgan_synthetic,
        "CTGAN synthetic"
    )

    ctgan_synthetic.to_parquet(
        CTGAN_PATH,
        index=False
    )

    print("CTGAN synthetic data saved.")

print("CTGAN synthetic shape:", ctgan_synthetic.shape)


# ============================================================
# 7. NUMERIC FIDELITY
# ============================================================

print("\n[4/6] Calculating fidelity metrics...")


def calculate_numeric_fidelity(real, synthetic, method):

    rows = []

    for class_name in CLASS_LABELS:

        real_class = real[
            real[TARGET_COL] == class_name
        ]

        synthetic_class = synthetic[
            synthetic[TARGET_COL] == class_name
        ]

        if len(real_class) < 2 or len(synthetic_class) < 2:
            print(
                f"Warning: {method} - {class_name} "
                "has insufficient rows."
            )
            continue

        for col in NUMERIC_COLS:

            x = real_class[col].to_numpy(dtype=float)
            y = synthetic_class[col].to_numpy(dtype=float)

            rows.append({
                "method": method,
                "class": class_name,
                "feature": col,
                "ks_statistic": ks_2samp(x, y).statistic,
                "wasserstein_distance": wasserstein_distance(x, y)
            })

    return pd.DataFrame(rows)


# ============================================================
# 8. CATEGORICAL FIDELITY - TVD
# ============================================================

def calculate_categorical_fidelity(real, synthetic, method):

    rows = []

    for class_name in CLASS_LABELS:

        real_class = real[
            real[TARGET_COL] == class_name
        ]

        synthetic_class = synthetic[
            synthetic[TARGET_COL] == class_name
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
                    real_dist.get(category, 0.0)
                    - synthetic_dist.get(category, 0.0)
                )
                for category in categories
            )

            rows.append({
                "method": method,
                "class": class_name,
                "feature": col,
                "tvd": tvd
            })

    return pd.DataFrame(rows)


# ============================================================
# 9. CORRELATION SIMILARITY
# ============================================================

def calculate_correlation_fidelity(real, synthetic, method):

    real_corr = real[NUMERIC_COLS].corr().fillna(0)
    synthetic_corr = synthetic[NUMERIC_COLS].corr().fillna(0)

    difference = abs(real_corr - synthetic_corr)

    upper_triangle = difference.to_numpy()[
        np.triu_indices(
            len(NUMERIC_COLS),
            k=1
        )
    ]

    mean_difference = float(
        np.mean(upper_triangle)
    )

    similarity = 1 - (mean_difference / 2)

    difference.to_csv(
        OUTPUT_DIR /
        f"{method.lower()}_correlation_difference.csv"
    )

    return {
        "method": method,
        "mean_absolute_correlation_difference": mean_difference,
        "correlation_similarity": similarity
    }


# ============================================================
# 10. RUN FIDELITY EVALUATION
# ============================================================

synthetic_datasets = {
    "SMOTENC": smotenc_synthetic,
    "CTGAN": ctgan_synthetic
}

numeric_results = []
categorical_results = []
correlation_results = []

for method, synthetic in synthetic_datasets.items():

    print(f"\nEvaluating {method}...")

    numeric_results.append(
        calculate_numeric_fidelity(
            real_train,
            synthetic,
            method
        )
    )

    categorical_results.append(
        calculate_categorical_fidelity(
            real_train,
            synthetic,
            method
        )
    )

    correlation_results.append(
        calculate_correlation_fidelity(
            real_train,
            synthetic,
            method
        )
    )


numeric_df = pd.concat(
    numeric_results,
    ignore_index=True
)

categorical_df = pd.concat(
    categorical_results,
    ignore_index=True
)

correlation_df = pd.DataFrame(
    correlation_results
)


# Save detailed results.
numeric_df.to_csv(
    OUTPUT_DIR / "numeric_fidelity_metrics.csv",
    index=False
)

categorical_df.to_csv(
    OUTPUT_DIR / "categorical_fidelity_metrics.csv",
    index=False
)

correlation_df.to_csv(
    OUTPUT_DIR / "correlation_similarity.csv",
    index=False
)


# Numeric summary.
numeric_summary = (
    numeric_df.groupby("method")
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


# Categorical summary.
categorical_summary = (
    categorical_df.groupby("method")
    .agg(
        mean_tvd=("tvd", "mean")
    )
    .reset_index()
)

categorical_summary.to_csv(
    OUTPUT_DIR / "categorical_fidelity_summary.csv",
    index=False
)


# ============================================================
# 11. TRTR / TSTR UTILITY EVALUATION
# ============================================================

print("\n[5/6] Running TRTR / TSTR utility evaluation...")


# Fit preprocessing only on real training data.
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

X_train_real = preprocessor.fit_transform(
    real_train[FEATURE_COLS]
)

X_test_real = preprocessor.transform(
    real_test[FEATURE_COLS]
)

y_train_real = real_train[TARGET_COL]
y_test_real = real_test[TARGET_COL]


def evaluate_utility(X_train, y_train, method_name):

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test_real)

    return {
        "method": method_name,
        "accuracy": accuracy_score(
            y_test_real,
            predictions
        ),
        "precision_macro": precision_score(
            y_test_real,
            predictions,
            average="macro",
            zero_division=0
        ),
        "recall_macro": recall_score(
            y_test_real,
            predictions,
            average="macro",
            zero_division=0
        ),
        "macro_f1": f1_score(
            y_test_real,
            predictions,
            average="macro",
            zero_division=0
        ),
        "weighted_f1": f1_score(
            y_test_real,
            predictions,
            average="weighted",
            zero_division=0
        )
    }


utility_results = []


# TRTR: Train on real data, test on real test data.
utility_results.append(
    evaluate_utility(
        X_train_real,
        y_train_real,
        "TRTR_Real_Train"
    )
)


# SMOTENC: Train on real + SMOTENC synthetic data.
if AUGMENTED_PATH.exists():

    print("Loading existing SMOTENC augmented training data...")

    smotenc_augmented = load_parquet_checked(
        AUGMENTED_PATH,
        REQUIRED_COLS
    )

    smotenc_augmented = prepare_dataset(
        smotenc_augmented,
        "SMOTENC augmented"
    )

else:

    print(
        "Augmented SMOTENC file not found. "
        "Combining existing real and synthetic rows."
    )

    smotenc_augmented = pd.concat(
        [real_train, smotenc_synthetic],
        ignore_index=True
    )

X_smote = preprocessor.transform(
    smotenc_augmented[FEATURE_COLS]
)

y_smote = smotenc_augmented[TARGET_COL]

utility_results.append(
    evaluate_utility(
        X_smote,
        y_smote,
        "SMOTENC_Augmented"
    )
)


# CTGAN TSTR: Train on CTGAN synthetic data, test on real test data.
X_ctgan = preprocessor.transform(
    ctgan_synthetic[FEATURE_COLS]
)

y_ctgan = ctgan_synthetic[TARGET_COL]

utility_results.append(
    evaluate_utility(
        X_ctgan,
        y_ctgan,
        "CTGAN_TSTR"
    )
)


utility_df = pd.DataFrame(
    utility_results
)

utility_df.to_csv(
    OUTPUT_DIR / "tstr_trtr_utility_results.csv",
    index=False
)


# ============================================================
# 12. FINAL OUTPUT
# ============================================================

print("\n[6/6] FINAL RESULTS")

print("\n" + "=" * 70)
print("NUMERIC FIDELITY")
print("=" * 70)
print(numeric_summary.to_string(index=False))

print("\n" + "=" * 70)
print("CATEGORICAL FIDELITY")
print("=" * 70)
print(categorical_summary.to_string(index=False))

print("\n" + "=" * 70)
print("CORRELATION SIMILARITY")
print("=" * 70)
print(correlation_df.to_string(index=False))

print("\n" + "=" * 70)
print("TRTR / TSTR UTILITY")
print("=" * 70)
print(utility_df.to_string(index=False))


execution_summary = pd.DataFrame([{
    "real_train_rows": len(real_train),
    "real_test_rows": len(real_test),
    "smotenc_synthetic_rows": len(smotenc_synthetic),
    "ctgan_synthetic_rows": len(ctgan_synthetic),
    "numeric_features": len(NUMERIC_COLS),
    "categorical_features": len(CATEGORICAL_COLS)
}])

execution_summary.to_csv(
    OUTPUT_DIR / "execution_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("ALL REMAINING EVALUATIONS COMPLETED")
print("=" * 70)

print("Output folder:")
print(OUTPUT_DIR.resolve())
