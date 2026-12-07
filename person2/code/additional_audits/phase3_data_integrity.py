"""Shared helpers for mask-aware phase 3 data corrections."""

import numpy as np
import pandas as pd


def mask_values(mask_df, column, row_count):
    """Return positional Boolean mask values; missing mask entries mean False."""
    if column not in mask_df.columns:
        return np.zeros(row_count, dtype=bool)
    if len(mask_df) != row_count:
        raise ValueError(f"Mask row count mismatch for {column}.")
    return mask_df[column].fillna(False).astype(bool).to_numpy()


def assign_masked_values(df, mask_df, column, values):
    """Assign computed values only where that target feature was imputed."""
    if column not in df.columns or column not in mask_df.columns:
        return df
    positions = mask_values(mask_df, column, len(df))
    computed = values.reindex(df.index) if isinstance(values, pd.Series) else pd.Series(values, index=df.index)
    df.loc[positions, column] = computed.loc[positions]
    return df


def restore_unmasked_features(df, original_df, mask_df, id_column="match_id"):
    """Restore every unmasked feature from its original row, matched by ID."""
    if len(df) != len(mask_df):
        raise ValueError("Mask and data row counts do not match.")
    if id_column not in df.columns or id_column not in original_df.columns:
        raise ValueError(f"Both dataframes must contain {id_column}.")
    if not df[id_column].is_unique or not original_df[id_column].is_unique:
        raise ValueError("Duplicate match_id prevents safe restoration.")
    original = original_df.set_index(id_column).reindex(df[id_column]).reset_index()
    if original[id_column].isna().any():
        raise ValueError("Original rows could not be aligned by match_id.")
    result = df.copy()
    for column in mask_df.columns:
        if column not in result.columns or column not in original.columns:
            continue
        imputed = mask_values(mask_df, column, len(result))
        result.loc[~imputed, column] = original.loc[~imputed, column].to_numpy()
    return result


def count_unmasked_changes(df, original_df, mask_df, id_column="match_id"):
    """Count exact unmasked cell differences with NaN/NaN treated as equal."""
    if len(df) != len(mask_df):
        raise ValueError("Mask and data row counts do not match.")
    original = original_df.set_index(id_column).reindex(df[id_column]).reset_index()
    if original[id_column].isna().any():
        raise ValueError("Original rows could not be aligned by match_id.")
    changed = 0
    for column in mask_df.columns:
        if column not in df.columns or column not in original.columns:
            continue
        imputed = mask_values(mask_df, column, len(df))
        old = original[column].reset_index(drop=True)
        new = df[column].reset_index(drop=True)
        equal = (old.eq(new) | (old.isna() & new.isna())).fillna(False).to_numpy(dtype=bool)
        changed += int((~imputed & ~equal).sum())
    return changed


def count_masked_changes(left_df, right_df, mask_df):
    """Count exact mask=True value changes between two aligned pipeline stages."""
    if len(left_df) != len(right_df) or len(left_df) != len(mask_df):
        raise ValueError("Data and mask row counts do not match.")
    changed = 0
    for column in mask_df.columns:
        if column not in left_df.columns or column not in right_df.columns:
            continue
        imputed = mask_values(mask_df, column, len(left_df))
        left = left_df[column].reset_index(drop=True)
        right = right_df[column].reset_index(drop=True)
        equal = (left.eq(right) | (left.isna() & right.isna())).fillna(False).to_numpy(dtype=bool)
        changed += int((imputed & ~equal).sum())
    return changed
