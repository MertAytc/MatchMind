
import pandas as pd
import numpy as np
import joblib
import optuna

from pathlib import Path

from catboost import CatBoostClassifier

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# STEP 7.3 - CATBOOST + OPTUNA HYPERPARAMETER TUNING
# Bookmaker: Bet365
# ============================================================

BASE_DIR = Path("data/classification_data/bet365")

OUTPUT_DIR = Path(
    "data/classification_results/bet365/catboost"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ["mean", "knn", "iterative"]

CLASS_LABELS = [
    "Home Win",
    "Draw",
    "Away Win"
]

RANDOM_STATE = 42
N_SPLITS = 3
N_TRIALS = 12

THREAD_COUNT = 4


# ------------------------------------------------------------
# 1. CROSS-VALIDATION
# ------------------------------------------------------------

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ------------------------------------------------------------
# 2. MODEL CREATION
# ------------------------------------------------------------

def create_model(params):

    return CatBoostClassifier(

        loss_function="MultiClass",

        eval_metric="TotalF1",

        iterations=params["iterations"],

        depth=params["depth"],

        learning_rate=params["learning_rate"],

        l2_leaf_reg=params["l2_leaf_reg"],

        random_strength=params["random_strength"],

        bagging_temperature=params["bagging_temperature"],

        random_seed=RANDOM_STATE,

        verbose=False,

        allow_writing_files=False,

        thread_count=THREAD_COUNT
    )


# ------------------------------------------------------------
# 3. HYPERPARAMETER SEARCH SPACE
# ------------------------------------------------------------

def objective_factory(X_train, y_train):

    def objective(trial):

        params = {

            "iterations": trial.suggest_int(
                "iterations", 300, 700, step=100
            ),

            "depth": trial.suggest_int(
                "depth", 4, 8
            ),

            "learning_rate": trial.suggest_float(
                "learning_rate", 0.02, 0.15, log=True
            ),

            "l2_leaf_reg": trial.suggest_float(
                "l2_leaf_reg", 1.0, 10.0
            ),

            "random_strength": trial.suggest_float(
                "random_strength", 0.1, 2.0
            ),

            "bagging_temperature": trial.suggest_float(
                "bagging_temperature", 0.0, 5.0
            )
        }

        fold_scores = []

        for fold_number, (train_idx, val_idx) in enumerate(
            cv.split(X_train, y_train),
            start=1
        ):

            X_fold_train = X_train.iloc[train_idx]
            X_fold_val = X_train.iloc[val_idx]

            y_fold_train = y_train.iloc[train_idx]
            y_fold_val = y_train.iloc[val_idx]

            model = create_model(params)

            model.fit(
                X_fold_train,
                y_fold_train
            )

            predictions = np.asarray(
                model.predict(X_fold_val)
            ).reshape(-1)

            score = f1_score(
                y_fold_val,
                predictions,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0
            )

            fold_scores.append(score)

            trial.report(
                float(np.mean(fold_scores)),
                step=fold_number
            )

            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_scores))

    return objective


# ------------------------------------------------------------
# 4. MAIN EXPERIMENT
# ------------------------------------------------------------

all_results = []
all_trial_results = []

print("=" * 80)
print("STEP 7.3 - CATBOOST CLASSIFICATION")
print("OPTUNA HYPERPARAMETER TUNING")
print("=" * 80)


for method in METHODS:

    print("\n" + "=" * 80)
    print(f"IMPUTATION METHOD: {method.upper()}")
    print("=" * 80)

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

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train/test feature mismatch.")

    if X_train.isna().any().any():
        raise ValueError("Missing values in training data.")

    if X_test.isna().any().any():
        raise ValueError("Missing values in test data.")

    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    # --------------------------------------------------------
    # OPTUNA STUDY
    # --------------------------------------------------------

    print("\nStarting Optuna optimization...")
    print(f"Trials: {N_TRIALS}")
    print(f"Cross-validation folds: {N_SPLITS}")

    study = optuna.create_study(
        direction="maximize",
        study_name=f"catboost_{method}",
        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE
        )
    )

    objective = objective_factory(
        X_train,
        y_train
    )

    study.optimize(
        objective,
        n_trials=N_TRIALS,
        show_progress_bar=False
    )

    best_params = study.best_params
    best_cv_score = study.best_value

    print("\nBest Optuna CV Macro F1:", round(best_cv_score, 4))
    print("\nBest parameters:")

    for key, value in best_params.items():
        print(f"{key}: {value}")

    # --------------------------------------------------------
    # SAVE OPTUNA TRIALS
    # --------------------------------------------------------

    trials_df = study.trials_dataframe()

    trials_df.to_csv(
        OUTPUT_DIR / f"{method}_optuna_trials.csv",
        index=False
    )

    for trial in study.trials:

        all_trial_results.append({

            "method": method.upper(),

            "trial_number": trial.number,

            "state": trial.state.name,

            "macro_f1": trial.value,

            **trial.params

        })

    # --------------------------------------------------------
    # TRAIN FINAL MODEL
    # --------------------------------------------------------

    print("\nTraining final CatBoost model...")

    final_model = create_model(best_params)

    final_model.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # TEST EVALUATION
    # --------------------------------------------------------

    y_pred = np.asarray(
        final_model.predict(X_test)
    ).reshape(-1)

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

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

    print("\nTEST RESULTS")

    print(f"Accuracy:       {accuracy:.4f}")
    print(f"Precision:      {precision_macro:.4f}")
    print(f"Recall:         {recall_macro:.4f}")
    print(f"Macro F1:       {f1_macro:.4f}")
    print(f"Weighted F1:    {f1_weighted:.4f}")

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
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
    # CONFUSION MATRIX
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
    # FEATURE IMPORTANCE
    # --------------------------------------------------------

    importance = final_model.get_feature_importance()

    importance_df = pd.DataFrame({

        "feature": X_train.columns,

        "importance": importance

    }).sort_values(
        "importance",
        ascending=False
    )

    importance_df.to_csv(
        OUTPUT_DIR / f"{method}_feature_importance.csv",
        index=False
    )

    print("\nTop 10 Features:")

    print(
        importance_df.head(10).to_string(index=False)
    )

    # --------------------------------------------------------
    # SAVE PREDICTIONS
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
    # SAVE MODEL
    # --------------------------------------------------------

    joblib.dump(
        final_model,
        OUTPUT_DIR / f"{method}_catboost.joblib"
    )

    # --------------------------------------------------------
    # COLLECT RESULTS
    # --------------------------------------------------------

    all_results.append({

        "method": method.upper(),

        "best_cv_macro_f1": best_cv_score,

        "test_accuracy": accuracy,

        "test_precision_macro": precision_macro,

        "test_recall_macro": recall_macro,

        "test_f1_macro": f1_macro,

        "test_f1_weighted": f1_weighted,

        **{
            f"best_{key}": value
            for key, value in best_params.items()
        }

    })

    print(f"\nCompleted: {method.upper()}")


# ------------------------------------------------------------
# 5. SAVE GLOBAL RESULTS
# ------------------------------------------------------------

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    OUTPUT_DIR / "catboost_comparison.csv",
    index=False
)

trials_summary_df = pd.DataFrame(
    all_trial_results
)

trials_summary_df.to_csv(
    OUTPUT_DIR / "all_optuna_trials.csv",
    index=False
)


# ------------------------------------------------------------
# 6. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("CATBOOST - FINAL COMPARISON")
print("=" * 80)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nResults saved to:", OUTPUT_DIR)

print("\nSTEP 7.3 COMPLETED.")
