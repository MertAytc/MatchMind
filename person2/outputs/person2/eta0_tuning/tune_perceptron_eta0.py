"""Tune Perceptron eta0 on existing leakage-safe temporal folds.

Reuses phase-5 fold-imputed caches generated from raw data and masks. In each
fold the imputer had been fit only on that fold's training segment; this
script fits scaler/encoder anew inside each candidate/fold Pipeline. The final
holdout test is not read or evaluated.
"""
from pathlib import Path
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "outputs" / "person2" / "final" / "src"
sys.path.insert(0, str(SRC))
from data_loader import load_split, feature_types, TARGET, DATE, ID  # noqa: E402
from temporal_cv import expanding_window_splits  # noqa: E402
from perceptron_eta0_pipeline import build_perceptron_eta0  # noqa: E402

OUT = Path(__file__).resolve().parent
RES = OUT / "results"
FIG = OUT / "figures"
CACHE = ROOT / "outputs" / "person2" / "final" / "cache"
RES.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
METHODS = ["mean", "knn", "iterative"]
CLASSES = ["Away Win", "Draw", "Home Win"]
ETA0_VALUES = [float(x) for x in np.logspace(-6, 0, 13)]
SEED = 42


def check_resource(stage):
    memory = psutil.virtual_memory()
    entry = {
        "stage": stage,
        "available_ram_gib": round(memory.available / 2**30, 3),
        "rss_gib": round(psutil.Process().memory_info().rss / 2**30, 3),
    }
    with (RES / "resource_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    if memory.available < 2 * 2**30:
        raise MemoryError("Stopping because available RAM is below 2 GiB")
    return entry


def read_fold_cache(method, fold, train_idx, valid_idx, df, features):
    folder = CACHE / method / f"fold_{fold}"
    xtr = pd.read_parquet(folder / "X_train.parquet")
    xva = pd.read_parquet(folder / "X_valid.parquet")
    ytr = pd.read_parquet(folder / "y_train.parquet")[TARGET].astype(str)
    yva = pd.read_parquet(folder / "y_valid.parquet")[TARGET].astype(str)
    expected_train = df.iloc[train_idx][TARGET].reset_index(drop=True).astype(str)
    expected_valid = df.iloc[valid_idx][TARGET].reset_index(drop=True).astype(str)
    if list(xtr.columns) != features or list(xva.columns) != features:
        raise ValueError(f"{method} fold {fold}: cache feature schema/order mismatch")
    if len(xtr) != len(train_idx) or len(xva) != len(valid_idx):
        raise ValueError(f"{method} fold {fold}: cached row counts mismatch")
    if not ytr.reset_index(drop=True).equals(expected_train):
        raise ValueError(f"{method} fold {fold}: cached training targets misaligned")
    if not yva.reset_index(drop=True).equals(expected_valid):
        raise ValueError(f"{method} fold {fold}: cached validation targets misaligned")
    if xtr.isna().any().any() or xva.isna().any().any():
        raise ValueError(f"{method} fold {fold}: imputed cache still contains missing values")
    return xtr, xva, ytr.to_numpy(), yva.to_numpy()


def main():
    check_resource("start")
    df, mask, features = load_split()
    if not df[DATE].is_monotonic_increasing:
        raise ValueError("Training records are not chronological")
    numeric, categorical = feature_types(df, features)
    folds, fold_info = expanding_window_splits(df[DATE], df[TARGET], 5)
    fold_info.to_csv(RES / "fold_date_ranges.csv", index=False)
    if len(mask) != len(df) or not mask.index.equals(df.index):
        raise ValueError("Original mask no longer aligns with raw training rows")

    trial_fold_rows = []
    started = time.perf_counter()
    for method in METHODS:
        for fold, (train_idx, valid_idx) in enumerate(folds, 1):
            check_resource(f"{method}_fold_{fold}_load")
            xtr, xva, ytr, yva = read_fold_cache(
                method, fold, train_idx, valid_idx, df, features
            )
            for eta0 in ETA0_VALUES:
                check_resource(f"{method}_eta0_{eta0:g}_fold_{fold}")
                estimator = build_perceptron_eta0(
                    numeric, categorical, eta0=eta0, random_state=SEED
                )
                tic = time.perf_counter()
                estimator.fit(xtr, ytr)
                fit_seconds = time.perf_counter() - tic
                pred = estimator.predict(xva)
                trial_fold_rows.append(
                    {
                        "model": "perceptron",
                        "imputation": method,
                        "eta0": eta0,
                        "fold": fold,
                        "train_rows": len(train_idx),
                        "validation_rows": len(valid_idx),
                        "accuracy": accuracy_score(yva, pred),
                        "precision_macro": precision_score(
                            yva, pred, labels=CLASSES, average="macro", zero_division=0
                        ),
                        "recall_macro": recall_score(
                            yva, pred, labels=CLASSES, average="macro", zero_division=0
                        ),
                        "f1_macro": f1_score(
                            yva, pred, labels=CLASSES, average="macro", zero_division=0
                        ),
                        "fit_seconds": fit_seconds,
                    }
                )
                del estimator, pred
            del xtr, xva, ytr, yva
            print(f"Finished {method}, fold {fold}/5", flush=True)

    fold_results = pd.DataFrame(trial_fold_rows)
    fold_results.to_csv(RES / "perceptron_eta0_trial_fold_metrics.csv", index=False)
    summary = (
        fold_results.groupby(["model", "imputation", "eta0"])
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("f1_macro", "mean"),
            macro_f1_std=("f1_macro", "std"),
            macro_precision_mean=("precision_macro", "mean"),
            macro_recall_mean=("recall_macro", "mean"),
            mean_fit_seconds=("fit_seconds", "mean"),
        )
        .reset_index()
        .sort_values(["imputation", "eta0"])
    )
    summary.to_csv(RES / "perceptron_eta0_summary.csv", index=False)

    best_rows = []
    for method in METHODS:
        candidates = summary[summary.imputation == method].sort_values(
            ["macro_f1_mean", "eta0"], ascending=[False, False]
        )
        best = candidates.iloc[0]
        best_rows.append(best.to_dict())
    best = pd.DataFrame(best_rows)
    best.to_csv(RES / "perceptron_eta0_best_by_imputation.csv", index=False)
    best_by_method = {
        row["imputation"]: {
            "eta0": float(row["eta0"]),
            "mean_cv_macro_f1": float(row["macro_f1_mean"]),
            "std_cv_macro_f1": float(row["macro_f1_std"]),
            "mean_cv_accuracy": float(row["accuracy_mean"]),
            "std_cv_accuracy": float(row["accuracy_std"]),
        }
        for row in best.to_dict("records")
    }
    (RES / "perceptron_eta0_best_params.json").write_text(
        json.dumps(
            {
        "selected_by": "mean 5-fold chronological validation macro-F1",
                "eta0_candidates": ETA0_VALUES,
                "best_by_imputation": best_by_method,
                "final_test_used": False,
                "scikit_learn": sklearn.__version__,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    chosen_rows = []
    for method, cfg in best_by_method.items():
        chosen_rows.extend(
            fold_results[
                (fold_results.imputation == method)
                & (fold_results.eta0 == cfg["eta0"])
            ].to_dict("records")
        )
    pd.DataFrame(chosen_rows).to_csv(
        RES / "perceptron_eta0_selected_fold_metrics.csv", index=False
    )

    # Compare against the previous baseline's implicit sklearn default eta0=1.0.
    old = pd.read_csv(ROOT / "outputs/person2/final/results/perceptron_cv_fold_metrics.csv")
    old = old[(old.model == "perceptron") & (old.metric.isin(["accuracy", "f1_macro"]))]
    old_summary = (
        old.groupby(["method", "metric"]).value.agg(["mean", "std"]).reset_index()
    )
    old_summary.to_csv(RES / "perceptron_default_eta0_baseline.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for method in METHODS:
        rows = summary[summary.imputation == method]
        ax.errorbar(
            rows.eta0,
            rows.macro_f1_mean,
            yerr=rows.macro_f1_std,
            marker="o",
            capsize=3,
            label=method.title(),
        )
    ax.set_xscale("log")
    ax.set_xlabel("eta0 (constant Perceptron learning rate)")
    ax.set_ylabel("5-fold macro-F1 mean ± SD")
    ax.set_title("Perceptron learning-rate sensitivity")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(title="Imputation")
    fig.tight_layout()
    fig.savefig(FIG / "perceptron_eta0_macro_f1.png", dpi=170)
    plt.close(fig)

    lines = [
        "# Perceptron eta0 tuning — Person 2",
        "",
        "The previous builder omitted eta0, so scikit-learn used its default eta0=1.0. This addendum tunes the Perceptron update step size explicitly without changing the previous source files or results.",
        "",
        "## Protocol",
        "",
        f"- Python 3.12 environment; scikit-learn {sklearn.__version__}; CPU and sequential fits.",
        "- Search metric: mean macro-F1 across the same five expanding chronological folds; candidate with the highest mean selected separately for Mean, KNN, and Iterative imputation. Exact score ties choose the largest eta0 on that plateau.",
        "- Candidate grid: " + ", ".join(f"{x:g}" for x in ETA0_VALUES) + ". Other Perceptron settings stay fixed: max_iter=1000, tol=0.001, alpha=0.0001, penalty=None, random_state=42.",
        "- Existing fold caches were checked against the raw train target rows, row counts, feature order, and missing values. Imputers in those caches were trained only on the relevant fold training data. StandardScaler and OneHotEncoder are inside each Perceptron Pipeline and are fitted anew on that fold's training data.",
        "- The test set was not read for tuning and no new final test evaluation was run.",
        "",
        "## Best eta0 by imputation",
        "",
        "| Imputation | Best eta0* | Tuned accuracy ± SD | Default accuracy | Δ accuracy | Tuned macro-F1 ± SD | Default macro-F1 | Δ macro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in best.to_dict("records"):
        method = row["imputation"]
        default_acc = old_summary[
            (old_summary.method == method) & (old_summary.metric == "accuracy")
        ].iloc[0]["mean"]
        default_f1 = old_summary[
            (old_summary.method == method) & (old_summary.metric == "f1_macro")
        ].iloc[0]["mean"]
        lines.append(
            f"| {method.title()} | {row['eta0']:.4g} | "
            f"{row['accuracy_mean']:.4f} ± {row['accuracy_std']:.4f} | "
            f"{default_acc:.4f} | {row['accuracy_mean'] - default_acc:+.4f} | "
            f"{row['macro_f1_mean']:.4f} ± {row['macro_f1_std']:.4f} | "
            f"{default_f1:.4f} | {row['macro_f1_mean'] - default_f1:+.4f} |"
        )
    lines += [
        "",
        "## Interpretation and limitation",
        "",
        "*For KNN and Iterative, several small eta0 values from 0.000001 through 0.003162 produced exactly the same fold metrics. The reported rate is the largest eta0 on that plateau; the data do not identify a unique optimum.",
        "eta0 is the step size in the Perceptron update. A larger value makes each update stronger; a smaller value makes updates more gradual. The selected value is data- and imputation-dependent, so one universal rate is not assumed. Accuracy decreased for KNN and Iterative because macro-F1 was the tuning objective.",
        "The same five CV folds select eta0 and report the tuning score; those CV means can therefore be mildly optimistic. The final test was kept untouched. For a strictly unbiased tuned-CV estimate, a nested temporal CV would be needed.",
        "",
        "## Files",
        "",
        f"- results/perceptron_eta0_summary.csv: all {len(ETA0_VALUES)} rates × 5 folds × 3 imputation methods.",
        "- results/perceptron_eta0_trial_fold_metrics.csv: fold-level metrics for each candidate.",
        "- results/perceptron_eta0_best_by_imputation.csv and perceptron_eta0_best_params.json: selected rates and scores.",
        "- results/perceptron_eta0_selected_fold_metrics.csv: fold scores at each method's selected rate.",
        "- results/perceptron_default_eta0_baseline.csv: prior default-rate CV baseline.",
        "- figures/perceptron_eta0_macro_f1.png: tuning curve.",
        "- perceptron_eta0_pipeline.py and tune_perceptron_eta0.py: reproducible implementation.",
        "",
    ]
    (OUT / "perceptron_eta0_tuning_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    elapsed = time.perf_counter() - started
    (RES / "execution_complete.txt").write_text(
        f"Completed {len(METHODS)} methods x {len(ETA0_VALUES)} eta0 values x 5 temporal folds in {elapsed:.1f} seconds. No test evaluation was run.\n",
        encoding="utf-8",
    )
    print(best[["imputation", "eta0", "accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std"]].to_string(index=False))
    print(f"Completed in {elapsed:.1f}s. Results: {RES}")


if __name__ == "__main__":
    main()
