"""
MULTI-BOOKMAKER PIPELINE
Runs imputation + SMOTENC + CTGAN + fidelity + TRTR/TSTR for:
Bet365, Pinnacle, SBOBET, Singbet.

Run from the project root:
python step6_8_all_bookmakers.py

Expected inputs:
data/train_test_split/{bookmaker}_train.parquet
data/train_test_split/{bookmaker}_test.parquet
data/train_test_split/{bookmaker}_train_mask.parquet
data/train_test_split/{bookmaker}_test_mask.parquet
data/model_a_categorical/{bookmaker}_features.parquet

Existing Bet365 results are NOT overwritten by default. Set
REPROCESS_BET365=True only if you intentionally want to rerun it.
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import cloudpickle
import sdv

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTENC
from scipy.stats import ks_2samp, wasserstein_distance
from sdv.metadata import Metadata
from sdv.single_table import CTGANSynthesizer

BOOKMAKERS = ["Bet365", "Pinnacle", "SBOBET", "Singbet"]
REPROCESS_BET365 = False
RANDOM_STATE = 42
TARGET = "target"
CLASSES = ["Home Win", "Draw", "Away Win"]

ROOT = Path("data")
SPLIT_DIR = ROOT / "train_test_split"
ORIGINAL_DIR = ROOT / "model_a_categorical"
IMPUTATION_ROOT = ROOT / "imputation_final"
SYNTHETIC_ROOT = ROOT / "synthetic_data"

EXCLUDED = {
    "bookmaker", "match_id", "first_odds_time", "last_odds_time",
    "kickoff_utc", "prediction_time", TARGET
}

def log(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)

def load_inputs(bookmaker):
    key = bookmaker.lower()
    paths = {
        "train": SPLIT_DIR / f"{key}_train.parquet",
        "test": SPLIT_DIR / f"{key}_test.parquet",
        "train_mask": SPLIT_DIR / f"{key}_train_mask.parquet",
        "test_mask": SPLIT_DIR / f"{key}_test_mask.parquet",
        "original": ORIGINAL_DIR / f"{key}_features.parquet",
    }
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{bookmaker}: required input files missing:\n" + "\n".join(missing)
        )
    return {k: pd.read_parquet(v) for k, v in paths.items()}

def imputation_stage(bookmaker, data):
    out = IMPUTATION_ROOT / key_name(bookmaker)
    out.mkdir(parents=True, exist_ok=True)

    train, test = data["train"].copy(), data["test"].copy()
    train_mask, test_mask = data["train_mask"], data["test_mask"]
    original = data["original"]

    if "match_id" not in original or "match_id" not in train or "match_id" not in test:
        raise ValueError(f"{bookmaker}: match_id is required for alignment.")
    if not original["match_id"].is_unique:
        raise ValueError(f"{bookmaker}: original match_id is not unique.")
    if not train["match_id"].is_unique or not test["match_id"].is_unique:
        raise ValueError(f"{bookmaker}: split match_id is not unique.")

    indexed = original.set_index("match_id")
    original_train = indexed.loc[train["match_id"]].reset_index()
    original_test = indexed.loc[test["match_id"]].reset_index()

    if len(train_mask) != len(train) or len(test_mask) != len(test):
        raise ValueError(f"{bookmaker}: mask row count mismatch.")
    if not original_train["match_id"].equals(train["match_id"]):
        raise ValueError(f"{bookmaker}: train alignment failed.")
    if not original_test["match_id"].equals(test["match_id"]):
        raise ValueError(f"{bookmaker}: test alignment failed.")

    feature_cols = [c for c in train.columns if c not in EXCLUDED]
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(train[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    # Ensure original values used for evaluation are aligned and feature-complete.
    methods = ["mean", "knn", "iterative"]
    summary = []

    for method in methods:
        print(f"\n{bookmaker}: imputation = {method}")
        Xtr_num = train[numeric_cols].copy()
        Xte_num = test[numeric_cols].copy()
        Xtr_cat = train[categorical_cols].astype(object).copy()
        Xte_cat = test[categorical_cols].astype(object).copy()

        for c in categorical_cols:
            Xtr_cat[c] = Xtr_cat[c].where(Xtr_cat[c].notna(), np.nan)
            Xte_cat[c] = Xte_cat[c].where(Xte_cat[c].notna(), np.nan)

        if method == "mean":
            scaler = None
            imp = SimpleImputer(strategy="mean", keep_empty_features=True)
            tr_num = imp.fit_transform(Xtr_num)
            te_num = imp.transform(Xte_num)
        else:
            scaler = StandardScaler()
            tr_scaled = scaler.fit_transform(Xtr_num)
            te_scaled = scaler.transform(Xte_num)
            if method == "knn":
                imp = KNNImputer(n_neighbors=5, weights="distance", keep_empty_features=True)
            else:
                imp = IterativeImputer(max_iter=10, random_state=RANDOM_STATE,
                                       initial_strategy="mean", keep_empty_features=True)
            tr_num = scaler.inverse_transform(imp.fit_transform(tr_scaled))
            te_num = scaler.inverse_transform(imp.transform(te_scaled))

        cat_imp = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
        tr_cat = cat_imp.fit_transform(Xtr_cat)
        te_cat = cat_imp.transform(Xte_cat)

        train_done, test_done = train.copy(), test.copy()
        train_done[numeric_cols] = pd.DataFrame(tr_num, columns=numeric_cols, index=train.index)
        test_done[numeric_cols] = pd.DataFrame(te_num, columns=numeric_cols, index=test.index)
        if categorical_cols:
            train_done[categorical_cols] = pd.DataFrame(tr_cat, columns=categorical_cols, index=train.index)
            test_done[categorical_cols] = pd.DataFrame(te_cat, columns=categorical_cols, index=test.index)

        if train_done[feature_cols].isna().any().any() or test_done[feature_cols].isna().any().any():
            raise ValueError(f"{bookmaker}/{method}: missing values remain after imputation.")

        # Align originals for masked-cell reconstruction evaluation.
        orig_test = original_test.set_index("match_id").loc[test["match_id"]].reset_index()
        eval_rows_num, eval_rows_cat = [], []
        mask_aligned = test_mask.reset_index(drop=True)
        for col in numeric_cols:
            if col in mask_aligned.columns:
                m = mask_aligned[col].astype(bool).to_numpy()
                if m.any():
                    actual = pd.to_numeric(orig_test.loc[m, col])
                    pred = pd.to_numeric(test_done.loc[m, col])
                    eval_rows_num.append({
                        "feature": col, "masked_cells": int(m.sum()),
                        "MAE": mean_absolute_error(actual, pred),
                        "RMSE": np.sqrt(mean_squared_error(actual, pred))
                    })
        for col in categorical_cols:
            if col in mask_aligned.columns:
                m = mask_aligned[col].astype(bool).to_numpy()
                if m.any():
                    actual = orig_test.loc[m, col].astype(str).to_numpy()
                    pred = test_done.loc[m, col].astype(str).to_numpy()
                    eval_rows_cat.append({
                        "feature": col, "masked_cells": int(m.sum()),
                        "Accuracy": float(np.mean(actual == pred))
                    })

        method_dir = out / method
        method_dir.mkdir(parents=True, exist_ok=True)
        train_done.to_parquet(method_dir / f"{method}_train.parquet", index=False)
        test_done.to_parquet(method_dir / f"{method}_test.parquet", index=False)
        pd.DataFrame(eval_rows_num).to_csv(method_dir / "numeric_metrics.csv", index=False)
        pd.DataFrame(eval_rows_cat).to_csv(method_dir / "categorical_metrics.csv", index=False)

        # Final files for downstream synthetic/model scripts.
        train_done.to_parquet(out / f"{method}_train_final.parquet", index=False)
        test_done.to_parquet(out / f"{method}_test_final.parquet", index=False)

        summary.append({
            "method": method,
            "mean_MAE": pd.DataFrame(eval_rows_num)["MAE"].mean() if eval_rows_num else np.nan,
            "mean_RMSE": pd.DataFrame(eval_rows_num)["RMSE"].mean() if eval_rows_num else np.nan,
            "categorical_accuracy": pd.DataFrame(eval_rows_cat)["Accuracy"].mean() if eval_rows_cat else np.nan,
            "remaining_train_missing": int(train_done[feature_cols].isna().sum().sum()),
            "remaining_test_missing": int(test_done[feature_cols].isna().sum().sum())
        })

    pd.DataFrame(summary).to_csv(out / "imputation_comparison.csv", index=False)
    print(f"{bookmaker}: imputation complete -> {out}")
    return out

def key_name(bookmaker):
    return bookmaker.lower()

def synthetic_stage(bookmaker):
    key = key_name(bookmaker)
    base = IMPUTATION_ROOT / key
    out = SYNTHETIC_ROOT / key
    out.mkdir(parents=True, exist_ok=True)

    real_train = pd.read_parquet(base / "iterative_train_final.parquet")
    real_test = pd.read_parquet(base / "iterative_test_final.parquet")

    feature_cols = [c for c in real_train.columns if c not in EXCLUDED]
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(real_train[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    required = feature_cols + [TARGET]

    real_train = real_train[required].copy()
    real_test = real_test[required].copy()
    for c in categorical_cols + [TARGET]:
        real_train[c] = real_train[c].astype(str)
        real_test[c] = real_test[c].astype(str)

    if real_train.isna().any().any() or real_test.isna().any().any():
        raise ValueError(f"{bookmaker}: missing data before synthetic generation.")
    if set(real_train[TARGET].unique()) != set(CLASSES):
        raise ValueError(f"{bookmaker}: unexpected target labels.")

    # SMOTENC
    cat_idx = [real_train[feature_cols].columns.get_loc(c) for c in categorical_cols]
    smote = SMOTENC(categorical_features=cat_idx, sampling_strategy="not majority",
                    random_state=RANDOM_STATE, k_neighbors=5)
    X_res, y_res = smote.fit_resample(real_train[feature_cols], real_train[TARGET])
    augmented = pd.DataFrame(X_res, columns=feature_cols)
    augmented[TARGET] = np.asarray(y_res)
    synthetic_only = augmented.iloc[len(real_train):].copy()
    augmented.to_parquet(out / "smotenc_augmented_train.parquet", index=False)
    synthetic_only.to_parquet(out / "smotenc_synthetic_only.parquet", index=False)

    # CTGAN - SDV 2.2.0
    if sdv.__version__ != "2.2.0":
        raise RuntimeError(f"Expected SDV 2.2.0, found {sdv.__version__}")
    table_name = key
    metadata = Metadata.detect_from_dataframes(data={table_name: real_train})
    for c in categorical_cols + [TARGET]:
        metadata.update_column(table_name=table_name, column_name=c, sdtype="categorical")
    synthesizer = CTGANSynthesizer(
        metadata=metadata, epochs=50, batch_size=500, verbose=True,
        enforce_min_max_values=True, enforce_rounding=True, enable_gpu=True
    )
    synthesizer.fit({table_name: real_train})
    synthesizer.save(str(out / "ctgan_model.pkl"))
    sampled = synthesizer.sample(num_rows=len(real_train))
    if isinstance(sampled, dict):
        sampled = sampled[table_name] if table_name in sampled else next(iter(sampled.values()))
    ctgan = sampled[required].copy()
    for c in numeric_cols:
        ctgan[c] = pd.to_numeric(ctgan[c], errors="coerce")
    for c in categorical_cols + [TARGET]:
        ctgan[c] = ctgan[c].astype(str)
    if ctgan.isna().any().any():
        raise ValueError(f"{bookmaker}: CTGAN produced missing values.")
    ctgan.to_parquet(out / "ctgan_synthetic.parquet", index=False)

    # Fidelity: per-class and common-class macro summaries
    common_classes = ["Draw", "Away Win"]
    fidelity_rows, cat_rows = [], []
    for method, synth in [("SMOTENC", synthetic_only), ("CTGAN", ctgan)]:
        for cls in common_classes:
            r = real_train[real_train[TARGET] == cls]
            s = synth[synth[TARGET] == cls]
            if len(r) < 2 or len(s) < 2:
                continue
            for c in numeric_cols:
                fidelity_rows.append({
                    "method": method, "class": cls, "feature": c,
                    "KS": ks_2samp(r[c].astype(float), s[c].astype(float)).statistic,
                    "Wasserstein": wasserstein_distance(r[c].astype(float), s[c].astype(float))
                })
            for c in categorical_cols:
                rd, sd = r[c].value_counts(normalize=True), s[c].value_counts(normalize=True)
                cats = rd.index.union(sd.index)
                tvd = 0.5 * sum(abs(rd.get(x, 0) - sd.get(x, 0)) for x in cats)
                cat_rows.append({"method": method, "class": cls, "feature": c, "TVD": tvd})

    fdf, cdf = pd.DataFrame(fidelity_rows), pd.DataFrame(cat_rows)
    fdf.to_csv(out / "common_class_numeric_fidelity_detail.csv", index=False)
    cdf.to_csv(out / "common_class_categorical_fidelity_detail.csv", index=False)
    if not fdf.empty:
        fdf.groupby("method").agg(mean_KS=("KS", "mean"),
                                  mean_Wasserstein=("Wasserstein", "mean")).reset_index().to_csv(
            out / "common_class_numeric_fidelity_summary.csv", index=False)
    if not cdf.empty:
        cdf.groupby("method").agg(mean_TVD=("TVD", "mean")).reset_index().to_csv(
            out / "common_class_categorical_fidelity_summary.csv", index=False)

    # Correlation similarity (numeric predictors only)
    corr_rows = []
    for method, synth in [("SMOTENC", synthetic_only), ("CTGAN", ctgan)]:
        diff = (real_train[numeric_cols].corr().fillna(0) -
                synth[numeric_cols].corr().fillna(0)).abs()
        vals = diff.to_numpy()[np.triu_indices_from(diff.to_numpy(), k=1)]
        mean_diff = float(np.mean(vals))
        corr_rows.append({
            "method": method,
            "mean_absolute_correlation_difference": mean_diff,
            "correlation_similarity": 1 - mean_diff / 2
        })
        diff.to_csv(out / f"{method.lower()}_correlation_difference.csv")
    pd.DataFrame(corr_rows).to_csv(out / "correlation_similarity.csv", index=False)

    # TRTR / TSTR; preprocessing fitted only on real train
    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ])
    X_real = pre.fit_transform(real_train[feature_cols])
    X_test = pre.transform(real_test[feature_cols])
    y_real, y_test = real_train[TARGET], real_test[TARGET]

    def utility(X, y, label):
        model = RandomForestClassifier(n_estimators=200, max_depth=15,
                                       min_samples_leaf=2, random_state=RANDOM_STATE,
                                       n_jobs=-1)
        model.fit(X, y)
        pred = model.predict(X_test)
        return {
            "method": label,
            "accuracy": accuracy_score(y_test, pred),
            "precision_macro": precision_score(y_test, pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_test, pred, average="macro", zero_division=0),
            "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_test, pred, average="weighted", zero_division=0)
        }

    utility_rows = [utility(X_real, y_real, "TRTR_Real_Train")]
    X_aug = pre.transform(augmented[feature_cols])
    utility_rows.append(utility(X_aug, augmented[TARGET], "SMOTENC_Augmented"))
    X_ctgan = pre.transform(ctgan[feature_cols])
    utility_rows.append(utility(X_ctgan, ctgan[TARGET], "CTGAN_TSTR"))
    pd.DataFrame(utility_rows).to_csv(out / "trtr_tstr_utility.csv", index=False)

    print(f"{bookmaker}: synthetic generation + evaluation complete -> {out}")

def main():
    log("MULTI-BOOKMAKER IMPUTATION + SYNTHETIC DATA PIPELINE")
    print("SDV version:", sdv.__version__)
    for bookmaker in BOOKMAKERS:
        if bookmaker == "Bet365" and not REPROCESS_BET365:
            print("\nBet365: preserving existing results; skipping.")
            continue
        log(f"BOOKMAKER: {bookmaker}")
        inputs = load_inputs(bookmaker)
        imputation_stage(bookmaker, inputs)
        synthetic_stage(bookmaker)
    print("\nALL REQUESTED BOOKMAKERS PROCESSED.")

if __name__ == "__main__":
    main()
