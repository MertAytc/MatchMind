"""Kaggle CPU run: leakage-safe XGBoost and LightGBM on Bet365.

Uses the existing Person 2 five-fold expanding-window CV protocol, Mean
imputation fit inside each fold, sequential Optuna (15 trials/model), then
evaluates each tuned algorithm once on the untouched chronological holdout.
"""
from pathlib import Path
import gc
import json
import os
import platform
import subprocess
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

try:
    import numpy as np
    import pandas as pd
    import sklearn
    import optuna
    import xgboost
    import lightgbm
    import psutil
except ImportError as exc:
    print(f"Installing a missing Kaggle runtime dependency: {exc}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "xgboost==3.4.1", "lightgbm==4.7.0", "optuna==5.1.0", "pyarrow", "psutil"])
    import numpy as np
    import pandas as pd
    import sklearn
    import optuna
    import xgboost
    import lightgbm
    import psutil

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, label_binarize
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.base import clone
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

SEED = 42
N_SPLITS = 5
N_TRIALS = 15
THREADS = min(4, os.cpu_count() or 1)
CLASSES = ["Away Win", "Draw", "Home Win"]
LABEL_TO_INT = {label: i for i, label in enumerate(CLASSES)}
INT_TO_LABEL = {i: label for label, i in LABEL_TO_INT.items()}
INPUT_ROOT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working/xgb_lightgbm_results")
OUTPUT.mkdir(parents=True, exist_ok=True)
ID = "match_id"
DATE = "kickoff_utc"
TARGET = "target"
EXCLUDED = {"bookmaker", ID, "first_odds_time", "last_odds_time", DATE, "prediction_time", TARGET}


def resource(stage):
    vm = psutil.virtual_memory()
    record = {"stage": stage, "available_ram_gib": round(vm.available / 2**30, 3),
              "rss_gib": round(psutil.Process().memory_info().rss / 2**30, 3),
              "cpu_count": os.cpu_count(), "threads_per_model": THREADS}
    with open(OUTPUT / "resource_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    if vm.available < 2 * 2**30:
        raise MemoryError("Available RAM fell below 2 GiB; stopping safely")
    print("RESOURCE", json.dumps(record), flush=True)


def expanding_window_splits(dates, y, n_splits=5, min_train_fraction=0.5):
    """Same splitter as Person 2: equal kickoff times stay in one block."""
    dt = pd.to_datetime(pd.Series(dates), utc=True).reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    unique = pd.Index(dt.drop_duplicates().sort_values())
    if len(unique) < n_splits + 1:
        raise ValueError("Too few unique kickoff timestamps")
    first = max(1, int(len(unique) * min_train_fraction))
    if first >= len(unique) - n_splits + 1:
        first = len(unique) - n_splits
    blocks = np.array_split(unique[first:], n_splits)
    splits, records = [], []
    for fold, block in enumerate(blocks, 1):
        if len(block) == 0:
            raise ValueError("Empty validation date block")
        start = unique.get_loc(block[0])
        end = unique.get_loc(block[-1]) + 1
        tr = np.flatnonzero(dt.isin(unique[:start]).to_numpy())
        va = np.flatnonzero(dt.isin(unique[start:end]).to_numpy())
        if dt.iloc[tr].max() >= dt.iloc[va].min():
            raise AssertionError("Temporal ordering violated")
        ytr = y.iloc[tr].astype(str)
        yva = y.iloc[va].astype(str)
        if set(CLASSES) - set(ytr) or set(CLASSES) - set(yva):
            raise ValueError(f"A target class is absent in fold {fold}")
        records.append({"fold": fold, "train_start": str(dt.iloc[tr].min()),
            "train_end": str(dt.iloc[tr].max()), "valid_start": str(dt.iloc[va].min()),
            "valid_end": str(dt.iloc[va].max()), "train_rows": len(tr), "valid_rows": len(va),
            "train_class_counts": json.dumps(ytr.value_counts().to_dict()),
            "valid_class_counts": json.dumps(yva.value_counts().to_dict())})
        splits.append((tr, va))
    return splits, pd.DataFrame(records)


def make_preprocessor(numeric, categorical):
    num_pipe = SimpleImputer(strategy="mean", keep_empty_features=True)
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric), ("cat", cat_pipe, categorical)
    ], remainder="drop")


def make_model(name, params):
    common = dict(random_state=SEED, n_jobs=THREADS)
    if name == "xgboost":
        defaults = {"n_estimators": 500, "max_depth": 6, "learning_rate": 0.05,
                    "min_child_weight": 1.0, "subsample": 0.9,
                    "colsample_bytree": 0.9, "reg_lambda": 1.0}
        defaults.update(params)
        return XGBClassifier(**defaults, objective="multi:softprob", num_class=3,
            eval_metric="mlogloss", tree_method="hist", verbosity=0, **common)
    defaults = {"n_estimators": 600, "num_leaves": 31, "learning_rate": 0.05,
                "max_depth": -1, "min_child_samples": 20, "subsample": 0.9,
                "subsample_freq": 1, "colsample_bytree": 0.9,
                "reg_lambda": 1.0, "verbosity": -1, "importance_type": "gain"}
    defaults.update(params)
    return LGBMClassifier(**defaults, objective="multiclass", **common)


def predict_metrics(y_true, y_pred, proba):
    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "roc_auc_ovr_macro": roc_auc_score(y_true, proba, labels=[0, 1, 2], multi_class="ovr", average="macro"),
        "average_precision_macro": average_precision_score(y_bin, proba, average="macro"),
    }


def validate_split(df, mask, feature_cols, split_name):
    if len(df) != len(mask) or list(mask.columns) != feature_cols:
        raise ValueError(f"{split_name}: mask row/schema alignment failed")
    if df[ID].isna().any() or df[ID].duplicated().any():
        raise ValueError(f"{split_name}: match_id is missing or duplicated")
    missing = df[feature_cols].isna().to_numpy()
    m = mask[feature_cols].to_numpy(dtype=bool)
    if not missing[m].all() or missing[~m].any():
        raise ValueError(f"{split_name}: mask semantics/alignment failed")
    if df[TARGET].isna().any() or not set(df[TARGET].astype(str)).issubset(CLASSES):
        raise ValueError(f"{split_name}: invalid target values")
    if not df[DATE].is_monotonic_increasing:
        raise ValueError(f"{split_name}: rows are not chronological")


def main():
    resource("start")
    # Kaggle's mounted directory can differ from the dataset slug. Resolve by
    # the staged canonical filenames and record the actual mounted location.
    train_matches = list(INPUT_ROOT.rglob("bet365_train.parquet"))
    if len(train_matches) != 1:
        raise FileNotFoundError(f"Expected one bet365_train.parquet under {INPUT_ROOT}; found {train_matches}")
    INPUT = train_matches[0].parent
    print("KAGGLE_INPUT_FILES", [str(p) for p in INPUT.iterdir()], flush=True)
    train_path = INPUT / "bet365_train.parquet"
    test_path = INPUT / "bet365_test.parquet"
    train_mask_path = INPUT / "bet365_train_mask.parquet"
    test_mask_path = INPUT / "bet365_test_mask.parquet"
    if not all(p.is_file() for p in [test_path, train_mask_path, test_mask_path]):
        raise FileNotFoundError(f"Incomplete Kaggle dataset mount under {INPUT}")
    train = pd.read_parquet(train_path)
    train_mask = pd.read_parquet(train_mask_path).astype(bool)
    feature_cols = [c for c in train.columns if c not in EXCLUDED]
    test = pd.read_parquet(test_path)
    test_mask = pd.read_parquet(test_mask_path).astype(bool)
    if list(test.columns) != list(train.columns):
        raise ValueError("Train/test schemas differ")
    validate_split(train, train_mask, feature_cols, "train")
    validate_split(test, test_mask, feature_cols, "test")
    if set(train[ID]).intersection(set(test[ID])):
        raise ValueError("Train/test match_id overlap")
    if not train[DATE].max() <= test[DATE].min():
        raise ValueError("Train/test chronological split is invalid")

    numeric = [c for c in feature_cols if pd.api.types.is_numeric_dtype(train[c])]
    categorical = [c for c in feature_cols if c not in numeric]
    y = train[TARGET].astype(str).map(LABEL_TO_INT).to_numpy(dtype=int)
    splits, fold_info = expanding_window_splits(train[DATE], train[TARGET], N_SPLITS)
    fold_info.to_csv(OUTPUT / "fold_date_ranges.csv", index=False)
    profile = {"train_rows": len(train), "test_rows": len(test), "feature_count": len(feature_cols),
        "numeric_features": len(numeric), "categorical_features": len(categorical),
        "train_missing_rate": float(train_mask.to_numpy().mean()),
        "test_missing_rate": float(test_mask.to_numpy().mean()),
        "target_counts": train[TARGET].value_counts().to_dict(),
        "classes": CLASSES, "imputation": "Mean numeric + most-frequent categorical, fit separately inside each fold"}
    (OUTPUT / "data_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print("DATA_PROFILE", json.dumps(profile), flush=True)

    # Preprocessors are fit once per fold on that fold's training rows only;
    # transformed matrices can then be reused across sequential Optuna trials.
    fold_data = []
    for fold, (tr, va) in enumerate(splits, 1):
        resource(f"fold_{fold}_preprocessing")
        prep = make_preprocessor(numeric, categorical)
        xtr = prep.fit_transform(train.iloc[tr][feature_cols], y[tr])
        xva = prep.transform(train.iloc[va][feature_cols])
        fold_data.append((tr, va, xtr, xva, prep))
        print(f"FOLD {fold}: fit preprocessing on {len(tr)} training rows; transformed {len(va)} validation rows", flush=True)

    trial_frames = []
    best_params = {}
    for model_name in ["xgboost", "lightgbm"]:
        resource(f"{model_name}_optuna_start")
        def objective(trial):
            if model_name == "xgboost":
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 250, 700, step=50),
                    "max_depth": trial.suggest_int("max_depth", 3, 8),
                    "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                    "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 10.0, log=True),
                    "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
                    "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
                }
            else:
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 300, 900, step=100),
                    "num_leaves": trial.suggest_int("num_leaves", 15, 63, step=4),
                    "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                    "max_depth": trial.suggest_categorical("max_depth", [-1, 5, 7, 9]),
                    "min_child_samples": trial.suggest_int("min_child_samples", 10, 60, step=10),
                    "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
                    "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
                }
            scores = []
            for fold, (tr, va, xtr, xva, prep) in enumerate(fold_data, 1):
                resource(f"{model_name}_trial_{trial.number}_fold_{fold}")
                model = make_model(model_name, params)
                model.fit(xtr, y[tr])
                pred = model.predict(xva).astype(int)
                score = f1_score(y[va], pred, labels=[0, 1, 2], average="macro", zero_division=0)
                scores.append(score)
                del model, pred
                gc.collect()
            return float(np.mean(scores))

        study = optuna.create_study(direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED), study_name=f"{model_name}_mean_temporal_cv")
        study.optimize(objective, n_trials=N_TRIALS, n_jobs=1, show_progress_bar=True)
        best_params[model_name] = {"params": study.best_params, "mean_cv_macro_f1": study.best_value}
        frame = study.trials_dataframe(attrs=("number", "value", "params", "state", "duration"))
        frame.insert(0, "model", model_name)
        trial_frames.append(frame)
        frame.to_csv(OUTPUT / f"{model_name}_optuna_trials.csv", index=False)
        print(f"BEST {model_name}: {study.best_value:.6f} {json.dumps(study.best_params)}", flush=True)

    (OUTPUT / "best_parameters.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    cv_rows = []
    final_importance = []
    for model_name, conf in best_params.items():
        for fold, (tr, va, xtr, xva, prep) in enumerate(fold_data, 1):
            resource(f"{model_name}_best_cv_fold_{fold}")
            model = make_model(model_name, conf["params"])
            tic = time.perf_counter()
            model.fit(xtr, y[tr])
            fit_seconds = time.perf_counter() - tic
            pred = model.predict(xva).astype(int)
            for metric, value in predict_metrics(y[va], pred, model.predict_proba(xva)).items():
                cv_rows.append({"model": model_name, "imputation": "mean", "fold": fold,
                    "metric": metric, "value": value, "fit_seconds": fit_seconds})
            if model_name == "xgboost":
                names = prep.get_feature_names_out()
                scores = model.get_booster().get_score(importance_type="gain")
                for i, fname in enumerate(names):
                    final_importance.append({"model": model_name, "feature": fname,
                        "importance": float(scores.get(f"f{i}", 0.0))})
            elif model_name == "lightgbm":
                names = prep.get_feature_names_out()
                for fname, value in zip(names, model.feature_importances_):
                    final_importance.append({"model": model_name, "feature": fname,
                        "importance": float(value)})
            del model, pred
            gc.collect()
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(OUTPUT / "cv_fold_metrics.csv", index=False)
    cv_df.groupby(["model", "imputation", "metric"]).value.agg(["mean", "std"]).reset_index().to_csv(OUTPUT / "cv_summary_mean_std.csv", index=False)
    pd.DataFrame(final_importance).groupby(["model", "feature"], as_index=False).importance.mean().to_csv(OUTPUT / "feature_importance.csv", index=False)

    # Final holdout: after both Optuna studies and CV summaries are fixed.
    # The holdout is not used for hyperparameter or model selection.
    resource("final_train_fit_before_holdout")
    x_train = train[feature_cols].copy()
    x_test = test[feature_cols].copy()
    for col in categorical:
        x_train[col] = x_train[col].astype(object)
        x_test[col] = x_test[col].astype(object)
    final_prep = make_preprocessor(numeric, categorical)
    x_train_t = final_prep.fit_transform(x_train, y)
    x_test_t = final_prep.transform(x_test)
    y_test = test[TARGET].astype(str).map(LABEL_TO_INT).to_numpy(dtype=int)
    final_metrics, predictions = [], {ID: test[ID].to_numpy(), "actual": test[TARGET].astype(str).to_numpy()}
    for model_name, conf in best_params.items():
        resource(f"{model_name}_final_train_fit")
        model = make_model(model_name, conf["params"])
        model.fit(x_train_t, y)
        pred = model.predict(x_test_t).astype(int)
        proba = model.predict_proba(x_test_t)
        for metric, value in predict_metrics(y_test, pred, proba).items():
            final_metrics.append({"model": model_name, "imputation": "mean", "metric": metric, "value": value})
        predictions[f"predicted_{model_name}"] = [INT_TO_LABEL[int(v)] for v in pred]
        for i, label in enumerate(CLASSES):
            predictions[f"prob_{model_name}_{label}"] = proba[:, i]
        labels = [INT_TO_LABEL[int(v)] for v in pred]
        cm = confusion_matrix(test[TARGET].astype(str), labels, labels=CLASSES)
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(OUTPUT / f"{model_name}_test_confusion.csv")
        del model, pred, proba
        gc.collect()
    pd.DataFrame(final_metrics).to_csv(OUTPUT / "final_test_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUTPUT / "final_test_predictions.csv", index=False)
    versions = {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "optuna": optuna.__version__,
        "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__, "threads": THREADS,
        "gpu": False, "trials_per_model": N_TRIALS, "folds": N_SPLITS}
    (OUTPUT / "runtime_versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
    (OUTPUT / "execution_complete.txt").write_text("XGBoost and LightGBM CV tuning and one final holdout evaluation per model completed.", encoding="utf-8")
    print("FINAL_METRICS\n", pd.DataFrame(final_metrics).to_string(index=False), flush=True)
    print("OUTPUT_FILES", [p.name for p in OUTPUT.iterdir()], flush=True)


if __name__ == "__main__":
    main()
