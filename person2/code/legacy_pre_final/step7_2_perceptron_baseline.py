
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.linear_model import Perceptron
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# STEP 7.2 - PERCEPTRON BASELINE
# Bookmaker: Bet365
# ============================================================

BASE_DIR = Path("data/classification_data/bet365")

OUTPUT_DIR = Path("data/classification_results/bet365/perceptron")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ["mean", "knn", "iterative"]

CLASS_LABELS = [
    "Home Win",
    "Draw",
    "Away Win"
]

RANDOM_STATE = 42
N_SPLITS = 5

# ------------------------------------------------------------
# 1. CROSS-VALIDATION CONFIGURATION
# ------------------------------------------------------------

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
    "f1_weighted": "f1_weighted"
}

all_results = []
all_cv_results = []
all_reports = []

print("=" * 75)
print("STEP 7.2 - PERCEPTRON BASELINE")
print("=" * 75)

# ------------------------------------------------------------
# 2. PROCESS EACH IMPUTATION METHOD
# ------------------------------------------------------------

for method in METHODS:

    print("\n" + "=" * 75)
    print(f"IMPUTATION METHOD: {method.upper()}")
    print("=" * 75)

    method_dir = BASE_DIR / method

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    X_train = pd.read_parquet(
        method_dir / "X_train.parquet"
    )

    X_test = pd.read_parquet(
        method_dir / "X_test.parquet"
    )

    y_train = pd.read_parquet(
        method_dir / "y_train.parquet"
    )["target"]

    y_test = pd.read_parquet(
        method_dir / "y_test.parquet"
    )["target"]

    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train/test feature mismatch.")

    if X_train.isna().any().any() or X_test.isna().any().any():
        raise ValueError("Missing values detected.")

    if set(y_train.unique()) != set(CLASS_LABELS):
        raise ValueError("Unexpected training target classes.")

    if set(y_test.unique()) != set(CLASS_LABELS):
        raise ValueError("Unexpected test target classes.")

    # --------------------------------------------------------
    # 3. DEFINE BASELINE MODEL
    # --------------------------------------------------------

    model = Perceptron(
        max_iter=1000,
        tol=1e-3,
        random_state=RANDOM_STATE,
        class_weight=None,
        n_jobs=-1
    )

    # --------------------------------------------------------
    # 4. STRATIFIED 5-FOLD CROSS-VALIDATION
    # --------------------------------------------------------

    print("\nRunning Stratified 5-Fold Cross-Validation...")

    cv_output = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1
    )

    cv_metrics = {}

    print("\nCross-Validation Results:")

    for metric in scoring:

        values = cv_output[f"test_{metric}"]

        mean_value = values.mean()
        std_value = values.std()

        cv_metrics[metric] = mean_value

        print(
            f"{metric:18s}: "
            f"{mean_value:.4f} (+/- {std_value:.4f})"
        )

        all_cv_results.append({
            "method": method.upper(),
            "metric": metric,
            "fold_1": values[0],
            "fold_2": values[1],
            "fold_3": values[2],
            "fold_4": values[3],
            "fold_5": values[4],
            "mean": mean_value,
            "std": std_value
        })

    # --------------------------------------------------------
    # 5. FIT FINAL MODEL ON FULL TRAINING DATA
    # --------------------------------------------------------

    print("\nTraining final Perceptron model...")

    model.fit(X_train, y_train)

    # --------------------------------------------------------
    # 6. TEST SET EVALUATION
    # --------------------------------------------------------

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision_macro = precision_score(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    recall_macro = recall_score(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    f1_macro = f1_score(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        average="weighted",
        zero_division=0
    )

    print("\nTest Set Results:")
    print(f"Accuracy:       {accuracy:.4f}")
    print(f"Precision:      {precision_macro:.4f}")
    print(f"Recall:         {recall_macro:.4f}")
    print(f"Macro F1:       {f1_macro:.4f}")
    print(f"Weighted F1:    {f1_weighted:.4f}")

    # --------------------------------------------------------
    # 7. CLASSIFICATION REPORT
    # --------------------------------------------------------

    report = classification_report(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        target_names=CLASS_LABELS,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        OUTPUT_DIR / f"{method}_classification_report.csv"
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=CLASS_LABELS,
            target_names=CLASS_LABELS,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # 8. CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=CLASS_LABELS
    )

    cm_df = pd.DataFrame(
        cm,
        index=CLASS_LABELS,
        columns=CLASS_LABELS
    )

    cm_df.to_csv(
        OUTPUT_DIR / f"{method}_confusion_matrix.csv"
    )

    print("Confusion Matrix:")
    print(cm_df)

    # --------------------------------------------------------
    # 9. SAVE PREDICTIONS
    # --------------------------------------------------------

    predictions_df = pd.DataFrame({
        "actual": y_test.reset_index(drop=True),
        "predicted": pd.Series(y_pred)
    })

    predictions_df.to_csv(
        OUTPUT_DIR / f"{method}_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # 10. SAVE MODEL
    # --------------------------------------------------------

    joblib.dump(
        model,
        OUTPUT_DIR / f"{method}_perceptron.joblib"
    )

    # --------------------------------------------------------
    # 11. SAVE METRICS
    # --------------------------------------------------------

    all_results.append({
        "method": method.upper(),

        "cv_accuracy": cv_metrics["accuracy"],
        "cv_precision_macro": cv_metrics["precision_macro"],
        "cv_recall_macro": cv_metrics["recall_macro"],
        "cv_f1_macro": cv_metrics["f1_macro"],
        "cv_f1_weighted": cv_metrics["f1_weighted"],

        "test_accuracy": accuracy,
        "test_precision_macro": precision_macro,
        "test_recall_macro": recall_macro,
        "test_f1_macro": f1_macro,
        "test_f1_weighted": f1_weighted
    })

    print(f"\nSaved results for {method.upper()}.")

# ------------------------------------------------------------
# 12. SAVE COMPARISON TABLES
# ------------------------------------------------------------

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    OUTPUT_DIR / "perceptron_comparison.csv",
    index=False
)

cv_df = pd.DataFrame(all_cv_results)

cv_df.to_csv(
    OUTPUT_DIR / "perceptron_cv_details.csv",
    index=False
)

# ------------------------------------------------------------
# 13. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("PERCEPTRON BASELINE - FINAL COMPARISON")
print("=" * 75)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nSaved to:", OUTPUT_DIR)
print("\nSTEP 7.2 COMPLETED.")
