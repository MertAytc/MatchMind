"""Compare Bet365-only training with pooled four-bookmaker training.

The final test population is the original Bet365 holdout in both conditions.
All four bookmaker train files contribute only rows strictly earlier than the
Bet365 holdout boundary. Validation folds are the same Bet365 time blocks in
both conditions; validation labels are always Bet365 rows. This estimates
whether adding bookmaker histories helps predictions on Bet365 matches.

Kaggle inputs: the four providers' train/test parquet files and masks. The
companion ZIP contains these files under train_test_split/.
"""
from __future__ import annotations

import gc
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# Kaggle normally has XGBoost and sklearn. Install only missing packages.
try:
    import numpy as np
    import pandas as pd
    import sklearn
    import optuna
    import xgboost
    import psutil
    import matplotlib
except ImportError as exc:
    print(f"Installing a missing package: {exc}", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet",
                           "numpy", "pandas", "scikit-learn", "optuna",
                           "xgboost", "pyarrow", "psutil", "matplotlib"])
    import numpy as np
    import pandas as pd
    import sklearn
    import optuna
    import xgboost
    import psutil
    import matplotlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


SEED = 42
SCRIPT_PATH = Path(globals().get("__file__", Path.cwd() / "kaggle_compare_perceptron_xgboost.py")).resolve()
PROVIDERS = ["bet365", "pinnacle", "sbobet", "singbet"]
TARGET, ID, DATE = "target", "match_id", "kickoff_utc"
CLASSES = ["Away Win", "Draw", "Home Win"]
LABEL_TO_INT = {label: i for i, label in enumerate(CLASSES)}
EXCLUDED = {"bookmaker", ID, "first_odds_time", "last_odds_time", DATE,
            "prediction_time", TARGET}
THREADS = min(4, os.cpu_count() or 1)
SMOKE = os.environ.get("PERSON2_SMOKE_MODE", "0") == "1"
N_SPLITS = 2 if SMOKE else 5
N_TRIALS = 1 if SMOKE else 15
ETA_GRID = [0.001, 0.0031622776601683794] if SMOKE else [
    1e-6, 3.162277660168379e-6, 1e-5, 3.1622776601683795e-5,
    1e-4, 3.1622776601683794e-4, 1e-3, 0.0031622776601683794,
    0.01, 0.03162277660168379, 0.1, 0.31622776601683794, 1.0,
]
MIN_FREE_GIB = 2.0


def project_root() -> Path:
    for candidate in SCRIPT_PATH.parents:
        if (candidate / "data/train_test_split").is_dir():
            return candidate
    return Path.cwd()


def output_dir() -> Path:
    if os.environ.get("PERSON2_OUTPUT_DIR"):
        out = Path(os.environ["PERSON2_OUTPUT_DIR"])
    elif Path("/kaggle/working").exists():
        out = Path("/kaggle/working/all_bookmakers_comparison")
    else:
        out = project_root() / "outputs/person2/kaggle_all_bookmakers_test/results"
    out.mkdir(parents=True, exist_ok=True)
    return out


OUT = output_dir()


def log_resource(stage: str) -> None:
    vm = psutil.virtual_memory()
    row = {"time_utc": pd.Timestamp.now(tz="UTC").isoformat(), "stage": stage,
           "available_ram_gib": round(vm.available / 2**30, 3),
           "rss_gib": round(psutil.Process().memory_info().rss / 2**30, 3),
           "cpu_count": os.cpu_count(), "threads": THREADS}
    with (OUT / "resource_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print("RESOURCE", json.dumps(row), flush=True)
    if vm.available < MIN_FREE_GIB * 2**30:
        raise MemoryError("Free RAM fell below 2 GiB; stopping before the next fit.")


def locate_data() -> Path:
    """Find an unpacked split folder or extract the supplied ZIP without edits."""
    env_root = os.environ.get("PERSON2_INPUT_ROOT")
    roots = [Path(env_root)] if env_root else []
    roots += [Path("/kaggle/input"), project_root() / "data/train_test_split"]
    for root in roots:
        if root.is_dir():
            found = list(root.rglob("bet365_train.parquet"))
            if found:
                return found[0].parent
    kaggle = Path("/kaggle/input")
    if kaggle.exists():
        archives = list(kaggle.rglob("all_bookmakers_train_test_masks.zip"))
        if archives:
            dest = Path("/kaggle/working/all_bookmakers_input")
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archives[0]) as zf:
                zf.extractall(dest)
            found = list(dest.rglob("bet365_train.parquet"))
            if found:
                return found[0].parent
    raise FileNotFoundError(
        "Could not find bet365_train.parquet. Attach the companion input ZIP "
        "as a Kaggle dataset or set PERSON2_INPUT_ROOT to train_test_split/."
    )


def validate_frame(df: pd.DataFrame, mask: pd.DataFrame, features: list[str], name: str) -> None:
    if list(mask.columns) != features or len(df) != len(mask):
        raise ValueError(f"{name}: mask row count or feature order does not match data")
    if df[ID].isna().any() or df[ID].duplicated().any():
        raise ValueError(f"{name}: match_id must be present and unique within provider")
    if not df[DATE].is_monotonic_increasing:
        raise ValueError(f"{name}: rows are not in chronological order")
    if df[TARGET].isna().any() or not set(df[TARGET].astype(str)).issubset(CLASSES):
        raise ValueError(f"{name}: target has missing or unexpected values")
    miss = df[features].isna().to_numpy()
    mask_values = mask[features].to_numpy(dtype=bool)
    if not miss[mask_values].all() or miss[~mask_values].any():
        raise ValueError(f"{name}: missing-value mask does not match raw feature cells")


def load_training_sources(data_dir: Path):
    frames, masks, feature_cols = {}, {}, None
    profile = []
    for provider in PROVIDERS:
        path = data_dir / f"{provider}_train.parquet"
        mask_path = data_dir / f"{provider}_train_mask.parquet"
        if not path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Missing required train or mask file for {provider}")
        df = pd.read_parquet(path)
        mask = pd.read_parquet(mask_path).astype(bool)
        cols = [c for c in df.columns if c not in EXCLUDED]
        if feature_cols is None:
            feature_cols = cols
        elif cols != feature_cols:
            raise ValueError(f"{provider}: feature names/order differ from Bet365")
        validate_frame(df, mask, feature_cols, f"{provider} train")
        # Normalize the provider label and keep the original event order.
        df["bookmaker"] = provider
        frames[provider], masks[provider] = df, mask
        profile.append({"provider": provider, "rows": len(df),
                        "min_date": str(df[DATE].min()), "max_date": str(df[DATE].max()),
                        "mask_true_cells": int(mask.to_numpy().sum()),
                        "target_counts": df[TARGET].value_counts().to_dict()})
    return frames, masks, feature_cols, profile


def validate_cross_provider_identity(frames: dict[str, pd.DataFrame]) -> None:
    all_rows = pd.concat([df[[ID, DATE, TARGET]] for df in frames.values()], ignore_index=True)
    conflict_time = int((all_rows.groupby(ID)[DATE].nunique() > 1).sum())
    conflict_target = int((all_rows.groupby(ID)[TARGET].nunique() > 1).sum())
    if conflict_time or conflict_target:
        raise ValueError(f"Cross-provider match conflicts: kickoff={conflict_time}, target={conflict_target}")


def make_common_folds(bet365_train: pd.DataFrame):
    """Five date-block folds based only on Bet365 training dates, before test."""
    cutoff = pd.to_datetime(bet365_train[DATE], utc=True).max()
    clean = bet365_train[pd.to_datetime(bet365_train[DATE], utc=True) < cutoff]
    dates = pd.Index(pd.to_datetime(clean[DATE], utc=True).drop_duplicates().sort_values())
    if len(dates) < N_SPLITS + 2:
        raise ValueError("Not enough distinct pre-boundary dates for temporal CV")
    first = max(1, int(len(dates) * 0.5))
    blocks = np.array_split(dates[first:], N_SPLITS)
    folds, rows = [], []
    for fold_no, block in enumerate(blocks, 1):
        if not len(block):
            raise ValueError(f"Fold {fold_no} has no validation dates")
        start = block[0]
        # Validation membership is the current block only; training is expanding.
        tr_dates = dates[dates < start]
        va_dates = block
        tr_idx = np.flatnonzero(pd.to_datetime(clean[DATE], utc=True).isin(tr_dates).to_numpy())
        va_idx = np.flatnonzero(pd.to_datetime(clean[DATE], utc=True).isin(va_dates).to_numpy())
        tr_y, va_y = clean.iloc[tr_idx][TARGET].astype(str), clean.iloc[va_idx][TARGET].astype(str)
        if set(CLASSES) - set(tr_y) or set(CLASSES) - set(va_y):
            raise ValueError(f"Fold {fold_no} is missing a target class")
        if pd.to_datetime(clean.iloc[tr_idx][DATE], utc=True).max() >= pd.to_datetime(clean.iloc[va_idx][DATE], utc=True).min():
            raise AssertionError(f"Fold {fold_no} violates time order")
        folds.append((clean.iloc[tr_idx].copy(), clean.iloc[va_idx].copy()))
        rows.append({"fold": fold_no, "train_start": str(clean.iloc[tr_idx][DATE].min()),
                     "train_end": str(clean.iloc[tr_idx][DATE].max()),
                     "valid_start": str(clean.iloc[va_idx][DATE].min()),
                     "valid_end": str(clean.iloc[va_idx][DATE].max()),
                     "train_rows_bet365": len(tr_idx), "valid_rows_bet365": len(va_idx),
                     "valid_class_counts": json.dumps(va_y.value_counts().to_dict())})
    return folds, pd.DataFrame(rows), cutoff


def pool_before(pool_frames: dict[str, pd.DataFrame], start: pd.Timestamp) -> pd.DataFrame:
    # Strict inequality keeps simultaneous matches on one side of every split.
    pieces = [df[pd.to_datetime(df[DATE], utc=True) < start] for df in pool_frames.values()]
    result = pd.concat(pieces, ignore_index=True)
    result = result.sort_values([DATE, ID, "bookmaker"], kind="mergesort").reset_index(drop=True)
    return result


def sample_weights(df: pd.DataFrame, pooled: bool) -> np.ndarray | None:
    if not pooled:
        return None
    counts = df[ID].map(df[ID].value_counts()).to_numpy(dtype=float)
    return 1.0 / counts


def preprocessor(numeric: list[str], categorical: list[str], scale_numeric: bool):
    num_steps = [("imputer", SimpleImputer(strategy="mean", keep_empty_features=True))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric),
        ("cat", cat_pipe, categorical),
    ], remainder="drop")


def perceptron_pipeline(numeric, categorical, eta0):
    prep = preprocessor(numeric, categorical, scale_numeric=True)
    return Pipeline([("preprocess", prep), ("model", Perceptron(
        eta0=float(eta0), max_iter=1000, tol=1e-3, alpha=1e-4,
        penalty=None, random_state=SEED, n_jobs=1))])


def xgb_params(trial=None):
    if trial is None:
        raise ValueError("Optuna trial is required")
    return {
        "n_estimators": trial.suggest_int("n_estimators", 250, 700, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 10.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
    }


def build_xgb(params):
    return XGBClassifier(**params, objective="multi:softprob", num_class=3,
                         eval_metric="mlogloss", tree_method="hist",
                         random_state=SEED, n_jobs=THREADS, verbosity=0)


def metrics(y_true, y_pred):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0),
            "macro_precision": precision_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0),
            "macro_recall": recall_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0)}


def prepare_folds(mode, pool_frames, bet365_folds, numeric, cats, base_features):
    pooled = mode == "all_bookmakers_train"
    model_features = base_features + (["bookmaker"] if pooled else [])
    num_cols = list(numeric)
    cat_cols = list(cats) + (["bookmaker"] if pooled else [])
    fold_data = []
    for fold_no, (b_train, b_valid) in enumerate(bet365_folds, 1):
        log_resource(f"{mode}_fold_{fold_no}_preprocessing")
        start = pd.to_datetime(b_valid[DATE], utc=True).min()
        if pooled:
            train = pool_before(pool_frames, start)
            # Remove every validation fixture from pooled training, even if an
            # upstream kickoff timestamp unexpectedly differs across sources.
            val_ids = set(b_valid[ID])
            train = train[~train[ID].isin(val_ids)].reset_index(drop=True)
            val = b_valid.copy()
        else:
            train = b_train.copy()
            val = b_valid.copy()
        ytr = train[TARGET].astype(str).map(LABEL_TO_INT).to_numpy(dtype=int)
        yva = val[TARGET].astype(str).map(LABEL_TO_INT).to_numpy(dtype=int)
        if set(np.unique(ytr)) != set(range(3)) or set(np.unique(yva)) != set(range(3)):
            raise ValueError(f"{mode} fold {fold_no}: one or more classes missing")
        if set(train[ID]) & set(val[ID]):
            raise ValueError(f"{mode} fold {fold_no}: match_id contamination")
        wtr = sample_weights(train, pooled)
        Xtr, Xva = train[model_features], val[model_features]
        prep = preprocessor(num_cols, cat_cols, scale_numeric=False)
        xtr = prep.fit_transform(Xtr, ytr)
        xva = prep.transform(Xva)
        fold_data.append({"fold": fold_no, "train": train, "valid": val,
                          "ytr": ytr, "yva": yva, "wtr": wtr,
                          "xtr": xtr, "xva": xva,
                          "perceptron_features": model_features,
                          "num": num_cols, "cat": cat_cols})
        print(f"{mode} fold {fold_no}: model train rows={len(train)}, Bet365 validation rows={len(val)}", flush=True)
    return fold_data


def tune_and_score_perceptron(mode, fold_data):
    trial_rows, results_by_eta = [], {}
    for eta in ETA_GRID:
        fold_metrics = []
        preds_by_fold = []
        for fd in fold_data:
            model = perceptron_pipeline(fd["num"], fd["cat"], eta)
            fit_args = {} if fd["wtr"] is None else {"model__sample_weight": fd["wtr"]}
            model.fit(fd["train"][fd["perceptron_features"]], fd["train"][TARGET].astype(str), **fit_args)
            pred = model.predict(fd["valid"][fd["perceptron_features"]])
            fold_metrics.append(metrics(fd["valid"][TARGET].astype(str), pred))
            preds_by_fold.append(pred)
            del model
        mean_f1 = float(np.mean([r["macro_f1"] for r in fold_metrics]))
        results_by_eta[eta] = (fold_metrics, preds_by_fold)
        trial_rows.append({"condition": mode, "eta0": eta, "cv_macro_f1_mean": mean_f1,
                           "cv_macro_f1_std": float(np.std([r["macro_f1"] for r in fold_metrics], ddof=1))})
    # If several rates tie, choose the largest value on the best-score plateau.
    best_score = max(r["cv_macro_f1_mean"] for r in trial_rows)
    best_eta = max(r["eta0"] for r in trial_rows if np.isclose(r["cv_macro_f1_mean"], best_score, atol=1e-12))
    chosen_metrics, _ = results_by_eta[best_eta]
    cv_rows = [{"condition": mode, "model": "perceptron", "fold": i + 1,
                **row, "eta0": best_eta} for i, row in enumerate(chosen_metrics)]
    return best_eta, trial_rows, cv_rows


def tune_and_score_xgb(mode, fold_data):
    study = optuna.create_study(direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED), study_name=f"{mode}_xgb")
    def objective(trial):
        params = xgb_params(trial)
        scores = []
        for fd in fold_data:
            log_resource(f"{mode}_xgb_trial_{trial.number}_fold_{fd['fold']}")
            model = build_xgb(params)
            fit_args = {} if fd["wtr"] is None else {"sample_weight": fd["wtr"]}
            model.fit(fd["xtr"], fd["ytr"], **fit_args)
            pred_num = model.predict(fd["xva"]).astype(int)
            pred = [CLASSES[i] for i in pred_num]
            truth = [CLASSES[i] for i in fd["yva"]]
            scores.append(f1_score(truth, pred, average="macro", labels=CLASSES, zero_division=0))
            del model
        return float(np.mean(scores))
    study.optimize(objective, n_trials=N_TRIALS, n_jobs=1, show_progress_bar=False)
    best = study.best_params
    trial_df = study.trials_dataframe(attrs=("number", "value", "params", "state", "duration"))
    trial_df.insert(0, "condition", mode)
    cv_rows = []
    for fd in fold_data:
        model = build_xgb(best)
        fit_args = {} if fd["wtr"] is None else {"sample_weight": fd["wtr"]}
        model.fit(fd["xtr"], fd["ytr"], **fit_args)
        pred = [CLASSES[i] for i in model.predict(fd["xva"]).astype(int)]
        truth = [CLASSES[i] for i in fd["yva"]]
        cv_rows.append({"condition": mode, "model": "xgboost", "fold": fd["fold"],
                        **metrics(truth, pred), "params_json": json.dumps(best)})
        del model
    del study
    gc.collect()
    return best, trial_df, cv_rows


def evaluate_holdout(mode, pooled, pool_frames, bet365_train, test, test_mask,
                     feature_cols, numeric, categorical, eta0, xgb_best):
    # Final fitting is done only after both conditions have finished CV selection.
    cutoff = pd.to_datetime(test[DATE], utc=True).min()
    train = pool_before(pool_frames, cutoff) if pooled else bet365_train[
        pd.to_datetime(bet365_train[DATE], utc=True) < cutoff].copy()
    test = test.copy()
    test["bookmaker"] = "bet365"
    selected_features = feature_cols + (["bookmaker"] if pooled else [])
    cats = categorical + (["bookmaker"] if pooled else [])
    overlap = set(train[ID]) & set(test[ID])
    if overlap:
        raise ValueError(f"{mode}: {len(overlap)} test match IDs appear in training sources")
    if pd.to_datetime(train[DATE], utc=True).max() >= cutoff:
        raise ValueError(f"{mode}: training includes a match at/after the test boundary")
    if list(test_mask.columns) != feature_cols or len(test_mask) != len(test):
        raise ValueError("Bet365 test mask shape/schema mismatch")
    miss = test[feature_cols].isna().to_numpy(); m = test_mask[feature_cols].to_numpy(dtype=bool)
    if not miss[m].all() or miss[~m].any():
        raise ValueError("Bet365 test mask does not match test missing values")
    wtr = sample_weights(train, pooled)
    Xtr, Xte = train[selected_features], test[selected_features]
    ytr = train[TARGET].astype(str)
    yte = test[TARGET].astype(str)
    records, preds_out = [], {ID: test[ID].to_numpy(), "actual": yte.to_numpy()}
    for name, estimator in [("perceptron", "perceptron"), ("xgboost", "xgboost")]:
        log_resource(f"{mode}_{name}_final_fit")
        prep = preprocessor(numeric, cats, scale_numeric=(name == "perceptron"))
        xt = prep.fit_transform(Xtr, ytr)
        xv = prep.transform(Xte)
        if name == "perceptron":
            model = Perceptron(eta0=float(eta0), max_iter=1000, tol=1e-3,
                alpha=1e-4, penalty=None, random_state=SEED, n_jobs=1)
        else:
            model = build_xgb(xgb_best)
        fit_args = {} if wtr is None else {"sample_weight": wtr}
        model.fit(xt, ytr if name == "perceptron" else ytr.map(LABEL_TO_INT).to_numpy(), **fit_args)
        raw_pred = model.predict(xv)
        pred = [CLASSES[int(x)] for x in raw_pred] if name == "xgboost" else [str(x) for x in raw_pred]
        for key, value in metrics(yte, pred).items():
            records.append({"condition": mode, "model": name, "metric": key, "value": value})
        preds_out[f"prediction_{name}"] = pred
        cm = confusion_matrix(yte, pred, labels=CLASSES)
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(OUT / f"{mode}_{name}_confusion_matrix.csv")
        del model, prep, xt, xv
        gc.collect()
    return records, preds_out


def make_comparison_plot(cv_summary, test_df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    models = ["perceptron", "xgboost"]
    conditions = ["bet365_only", "all_bookmakers_train"]
    x = np.arange(len(models)); width = 0.34
    for j, cond in enumerate(conditions):
        means, stds = [], []
        for model in models:
            row = cv_summary[(cv_summary.condition == cond) & (cv_summary.model == model)].iloc[0]
            means.append(float(row.macro_f1_mean)); stds.append(float(row.macro_f1_std))
        axes[0].bar(x + (j - 0.5) * width, means, width, yerr=stds,
                    label="Bet365 only" if j == 0 else "All four train sources")
        tests = []
        for model in models:
            row = test_df[(test_df.condition == cond) & (test_df.model == model) & (test_df.metric == "macro_f1")].iloc[0]
            tests.append(float(row.value))
        axes[1].bar(x + (j - 0.5) * width, tests, width,
                    label="Bet365 only" if j == 0 else "All four train sources")
    for ax, title in zip(axes, ["Temporal CV Macro-F1", "Bet365 holdout Macro-F1"]):
        ax.set_xticks(x, [m.title() for m in models]); ax.set_ylim(0, 1)
        ax.set_title(title); ax.set_ylabel("Score"); ax.legend(frameon=False)
    fig.suptitle("Same Bet365 validation and final test matches")
    fig.tight_layout()
    fig.savefig(OUT / "bet365_vs_all_bookmakers_macro_f1.png", dpi=170)
    plt.close(fig)


def write_comparison_report(cv_summary, test_df, params):
    rows = []
    for model in ["perceptron", "xgboost"]:
        c0 = cv_summary[(cv_summary.condition == "bet365_only") & (cv_summary.model == model)].iloc[0]
        c1 = cv_summary[(cv_summary.condition == "all_bookmakers_train") & (cv_summary.model == model)].iloc[0]
        for metric in ["accuracy_mean", "macro_f1_mean"]:
            rows.append({"model": model, "metric": metric,
                         "bet365_only": float(c0[metric]),
                         "all_bookmakers_train": float(c1[metric]),
                         "delta_all_minus_bet365": float(c1[metric] - c0[metric])})
        t0 = test_df[(test_df.condition == "bet365_only") & (test_df.model == model)]
        t1 = test_df[(test_df.condition == "all_bookmakers_train") & (test_df.model == model)]
        for metric in ["accuracy", "macro_f1"]:
            v0 = float(t0.loc[t0.metric == metric, "value"].iloc[0])
            v1 = float(t1.loc[t1.metric == metric, "value"].iloc[0])
            rows.append({"model": model, "metric": f"test_{metric}",
                         "bet365_only": v0, "all_bookmakers_train": v1,
                         "delta_all_minus_bet365": v1 - v0})
    delta = pd.DataFrame(rows)
    delta.to_csv(OUT / "all_bookmakers_effect.csv", index=False)
    def table_section(frame, metrics):
        out = []
        for _, r in frame.iterrows():
            out.append(f"| {r['model'].title()} | {r['bet365_only']:.4f} | "
                       f"{r['all_bookmakers_train']:.4f} | {r['delta_all_minus_bet365']:+.4f} |")
        return "\n".join(out)
    cvrows = delta[delta.metric.isin(["accuracy_mean", "macro_f1_mean"])].copy()
    testrows = delta[delta.metric.isin(["test_accuracy", "test_macro_f1"])].copy()
    text = [
        "# Bet365-only vs pooled bookmaker training",
        "",
        "This run trains Perceptron and XGBoost in two conditions. Both are "
        "validated on the same Bet365 temporal folds and evaluated on the same "
        "Bet365 holdout. The pooled condition uses only the other providers' "
        "training rows before the Bet365 holdout boundary.",
        "",
        "## Cross-validation",
        "",
        "| Model / metric | Bet365 only | All providers' train data | Difference |",
        "|---|---:|---:|---:|",
        *[f"| {r.model.title()} {r.metric.replace('_mean','')} | {r.bet365_only:.4f} | {r.all_bookmakers_train:.4f} | {r.delta_all_minus_bet365:+.4f} |" for _,r in cvrows.iterrows()],
        "",
        "## Final Bet365 holdout",
        "",
        "| Model / metric | Bet365 only | All providers' train data | Difference |",
        "|---|---:|---:|---:|",
        *[f"| {r.model.title()} {r.metric.replace('test_','')} | {r.bet365_only:.4f} | {r.all_bookmakers_train:.4f} | {r.delta_all_minus_bet365:+.4f} |" for _,r in testrows.iterrows()],
        "",
        "A positive difference means the pooled-training condition scored higher "
        "on this metric. Use the final holdout rows as the main generalization "
        "comparison; CV scores were used for tuning and may be mildly optimistic.",
        "",
        "The cross-provider data audit required matching kickoff times and "
        "targets for repeated match IDs. Training rows at or after the shared "
        "Bet365 boundary were excluded. Provider rows for one fixture received "
        "weights that sum to one. The test set was not used in tuning.",
        "",
        "## Selected settings",
        "",
        "```json",
        json.dumps(params, indent=2),
        "```",
    ]
    (OUT / "comparison_report.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main():
    log_resource("start")
    data_dir = locate_data()
    frames, masks, feature_cols, profile = load_training_sources(data_dir)
    validate_cross_provider_identity(frames)
    bet365_train = frames["bet365"]
    # The Bet365 train/test boundary shares a kickoff timestamp. To avoid
    # training on simultaneous matches, CV and final train exclude that time.
    folds, fold_dates, raw_cutoff = make_common_folds(bet365_train)
    cutoff_rows = []
    for provider, df in frames.items():
        kept = int((pd.to_datetime(df[DATE], utc=True) < raw_cutoff).sum())
        cutoff_rows.append({"provider": provider, "original_train_rows": len(df),
                            "rows_before_common_bet365_boundary": kept,
                            "excluded_at_or_after_boundary": len(df) - kept,
                            "common_boundary_exclusive": str(raw_cutoff)})
    pd.DataFrame(cutoff_rows).to_csv(OUT / "common_boundary_filter.csv", index=False)
    numeric = [c for c in feature_cols if pd.api.types.is_numeric_dtype(bet365_train[c])]
    categorical = [c for c in feature_cols if c not in numeric]
    # Both conditions use the same Bet365 validation rows and date boundaries.
    mode_cv, mode_params, mode_trials = {}, {}, []
    for mode in ["bet365_only", "all_bookmakers_train"]:
        print(f"\n=== {mode} ===", flush=True)
        pool_frames = {"bet365": frames["bet365"]} if mode == "bet365_only" else frames
        fold_data = prepare_folds(mode, pool_frames, folds, numeric, categorical, feature_cols)
        for fd in fold_data:
            fold_dates.loc[fold_dates.fold == fd["fold"], f"{mode}_model_train_rows"] = len(fd["train"])
            fold_dates.loc[fold_dates.fold == fd["fold"], f"{mode}_valid_bet365_rows"] = len(fd["valid"])
        eta0, eta_trials, p_cv = tune_and_score_perceptron(mode, fold_data)
        xgb_best, xgb_trials, x_cv = tune_and_score_xgb(mode, fold_data)
        mode_params[mode] = {"eta0": eta0, "xgboost": xgb_best}
        mode_cv[mode] = p_cv + x_cv
        mode_trials.extend(eta_trials)
        xgb_trials.to_csv(OUT / f"{mode}_xgboost_optuna_trials.csv", index=False)
        pd.DataFrame(eta_trials).to_csv(OUT / f"{mode}_perceptron_eta0_trials.csv", index=False)
        del fold_data
        gc.collect()
    fold_dates.to_csv(OUT / "common_bet365_fold_date_ranges.csv", index=False)
    pd.DataFrame(mode_cv["bet365_only"] + mode_cv["all_bookmakers_train"]).to_csv(OUT / "cv_fold_metrics.csv", index=False)
    cv_df = pd.DataFrame(mode_cv["bet365_only"] + mode_cv["all_bookmakers_train"])
    cv_summary = cv_df.groupby(["condition", "model"]).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        macro_precision_mean=("macro_precision", "mean"), macro_recall_mean=("macro_recall", "mean")).reset_index()
    cv_summary.to_csv(OUT / "cv_summary.csv", index=False)
    (OUT / "selected_parameters.json").write_text(json.dumps(mode_params, indent=2), encoding="utf-8")

    # Only now read the final holdout data. It is not used by Optuna or eta tuning.
    test = pd.read_parquet(data_dir / "bet365_test.parquet")
    test_mask = pd.read_parquet(data_dir / "bet365_test_mask.parquet").astype(bool)
    validate_frame(test, test_mask, feature_cols, "bet365 test")
    test_start = pd.to_datetime(test[DATE], utc=True).min()
    if test_start < raw_cutoff:
        raise ValueError("Bet365 holdout starts before the common training boundary")
    test_records, test_predictions = [], []
    for mode in ["bet365_only", "all_bookmakers_train"]:
        pool_frames = {"bet365": frames["bet365"]} if mode == "bet365_only" else frames
        recs, preds = evaluate_holdout(mode, mode == "all_bookmakers_train", pool_frames,
            bet365_train, test, test_mask, feature_cols, numeric, categorical,
            mode_params[mode]["eta0"], mode_params[mode]["xgboost"])
        test_records.extend(recs)
        if not test_predictions:
            test_predictions = preds
        else:
            for k in preds:
                if k not in {ID, "actual"}:
                    test_predictions[k] = preds[k]
    test_df = pd.DataFrame(test_records)
    test_df.to_csv(OUT / "final_bet365_test_metrics.csv", index=False)
    pd.DataFrame(test_predictions).to_csv(OUT / "final_bet365_test_predictions.csv", index=False)
    make_comparison_plot(cv_summary, test_df)
    write_comparison_report(cv_summary, test_df, mode_params)

    audit = {"data_dir": str(data_dir), "providers": profile,
             "common_boundary": str(raw_cutoff), "holdout_start": str(test_start),
             "folds": N_SPLITS, "xgboost_trials_per_condition": N_TRIALS,
             "eta0_candidates_per_condition": ETA_GRID, "thread_count": THREADS,
             "smoke_mode": SMOKE,
             "identity_check": "No cross-provider match_id kickoff/target conflicts in training files",
             "validation_population": "Bet365 rows only; same five time blocks in both conditions",
             "pool_weights": "Each match_id has total sample weight 1 across its available bookmaker rows",
             "test_policy": "Only Bet365 test; opened after CV/tuning and evaluated for both selected models"}
    (OUT / "data_and_protocol_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    print("\nCV SUMMARY\n", cv_summary.to_string(index=False), flush=True)
    print("\nFINAL TEST METRICS\n", test_df.to_string(index=False), flush=True)
    print("OUTPUT_DIR", OUT, "FILES", sorted(p.name for p in OUT.iterdir()), flush=True)
    (OUT / "execution_complete.txt").write_text(
        "Completed: common Bet365 temporal CV, sequential Optuna for XGBoost, "
        "eta0 grid for Perceptron, and one final Bet365 test evaluation per condition/model.\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
