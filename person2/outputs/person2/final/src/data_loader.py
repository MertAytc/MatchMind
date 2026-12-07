from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
TRAIN_PATH = ROOT / "data/train_test_split/bet365_train.parquet"
TEST_PATH = ROOT / "data/train_test_split/bet365_test.parquet"
TRAIN_MASK_PATH = ROOT / "data/train_test_split/bet365_train_mask.parquet"
TEST_MASK_PATH = ROOT / "data/train_test_split/bet365_test_mask.parquet"
TARGET = "target"
ID = "match_id"
DATE = "kickoff_utc"
EXCLUDED = {"bookmaker", ID, "first_odds_time", "last_odds_time", DATE, "prediction_time", TARGET}

def load_split(path=TRAIN_PATH, mask_path=TRAIN_MASK_PATH):
    df = pd.read_parquet(path)
    mask = pd.read_parquet(mask_path)
    feature_cols = [c for c in df.columns if c not in EXCLUDED]
    if len(df) != len(mask) or list(mask.columns) != feature_cols:
        raise ValueError("Mask row/column alignment failed")
    if df[ID].isna().any() or df[ID].duplicated().any():
        raise ValueError("match_id must be non-null and unique")
    if not df[feature_cols].isna().to_numpy()[mask.to_numpy(dtype=bool)].all():
        raise ValueError("Mask True does not align with missing feature cells")
    if df[feature_cols].isna().to_numpy()[~mask.to_numpy(dtype=bool)].any():
        raise ValueError("Unmasked feature cells unexpectedly missing")
    if not df[DATE].is_monotonic_increasing:
        raise ValueError("Input is not chronological")
    return df, mask.astype(bool), feature_cols

def feature_types(df, feature_cols):
    numeric = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in feature_cols if c not in numeric]
    return numeric, categorical
