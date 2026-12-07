import numpy as np
import pandas as pd

def expanding_window_splits(dates, y, n_splits=5, min_train_fraction=0.5):
    """Equal kickoff timestamps are atomic; validation windows are ordered unique-date blocks."""
    dt = pd.to_datetime(pd.Series(dates), utc=True).reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    unique = pd.Index(dt.drop_duplicates().sort_values())
    if len(unique) < n_splits + 1:
        raise ValueError("Too few unique kickoff timestamps")
    first = max(1, int(len(unique) * min_train_fraction))
    if first >= len(unique) - n_splits + 1:
        first = len(unique) - n_splits
    val_dates = np.array_split(unique[first:], n_splits)
    previous_end = first
    splits, records = [], []
    classes = sorted(y.dropna().unique().tolist())
    for fold, block in enumerate(val_dates, 1):
        if len(block) == 0: raise ValueError("Empty validation date block")
        start = unique.get_loc(block[0]); end = unique.get_loc(block[-1]) + 1
        train_dates, valid_dates = unique[:start], unique[start:end]
        tr = np.flatnonzero(dt.isin(train_dates).to_numpy())
        va = np.flatnonzero(dt.isin(valid_dates).to_numpy())
        if dt.iloc[tr].max() >= dt.iloc[va].min(): raise AssertionError("Temporal ordering violated")
        tr_counts = y.iloc[tr].value_counts().to_dict(); va_counts = y.iloc[va].value_counts().to_dict()
        records.append({"fold":fold,"train_start":dt.iloc[tr].min(),"train_end":dt.iloc[tr].max(),"valid_start":dt.iloc[va].min(),"valid_end":dt.iloc[va].max(),"train_rows":len(tr),"valid_rows":len(va),"train_class_counts":str({c:int(tr_counts.get(c,0)) for c in classes}),"valid_class_counts":str({c:int(va_counts.get(c,0)) for c in classes}),"missing_classes_train":str([c for c in classes if tr_counts.get(c,0)==0]),"missing_classes_valid":str([c for c in classes if va_counts.get(c,0)==0])})
        splits.append((tr,va)); previous_end=end
    return splits, pd.DataFrame(records)
