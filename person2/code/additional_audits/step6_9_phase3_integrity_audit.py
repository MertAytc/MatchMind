"""Independent phase 3 audit; publishes verified files only if all checks pass."""

from pathlib import Path
import numpy as np
import pandas as pd

from phase3_data_integrity import mask_values


ROOT = Path(".")
METHODS = ["mean", "knn", "iterative"]
SPLITS = ["train", "test"]
BASE_FEATURES = ROOT / "data" / "model_a_categorical" / "bet365_features.parquet"
MASKED_SOURCE = ROOT / "data" / "missing_data_experiment" / "bet365_features.parquet"
SOURCE_MASK = ROOT / "data" / "missing_data_experiment" / "bet365_features_mask.parquet"
SPLIT_DIR = ROOT / "data" / "train_test_split"
IMPUTATION_DIR = ROOT / "data" / "imputation_results" / "bet365"
CONSISTENCY_DIR = ROOT / "data" / "imputation_consistency_verified_v2" / "bet365"
CANDIDATE_DIR = ROOT / "data" / "imputation_phase3_candidate_v2" / "bet365"
OLD_FINAL_DIR = ROOT / "data" / "imputation_final" / "bet365"
VERIFIED_DIR = ROOT / "data" / "imputation_final_verified" / "bet365"
REPORT_DIR = ROOT / "outputs" / "person2" / "audit" / "phase3" / "reports_verified_v2"

REPORT_FILES = [
    REPORT_DIR / "phase3_train_integrity.csv",
    REPORT_DIR / "phase3_test_integrity.csv",
    REPORT_DIR / "phase3_correction_changes.csv",
    REPORT_DIR / "phase3_summary.csv",
]
for path in REPORT_FILES:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {path}")
if VERIFIED_DIR.exists() and any(VERIFIED_DIR.iterdir()):
    raise FileExistsError(f"Refusing to overwrite verified data: {VERIFIED_DIR}")

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def read(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def same_series(left, right):
    left = left.reset_index(drop=True)
    right = right.reset_index(drop=True)
    return (left.eq(right) | (left.isna() & right.isna())).fillna(False).to_numpy(dtype=bool)


def align_by_id(frame, ids, label):
    if "match_id" not in frame or frame["match_id"].duplicated().any():
        raise ValueError(f"{label}: match_id missing or duplicated")
    if set(frame["match_id"]) != set(ids):
        raise ValueError(f"{label}: match_id set differs")
    return frame.set_index("match_id").reindex(ids).reset_index()


def record_changes(records, dataset_type, method, stage, old, new, mask, ids, reason_masked, reason_observed):
    old_aligned = align_by_id(old, ids, f"{stage} old")
    new_aligned = align_by_id(new, ids, f"{stage} new")
    mask_frame = mask.copy()
    mask_frame.insert(0, "match_id", ids)
    mask_by_id = mask_frame.set_index("match_id").reindex(ids)
    for column in mask.columns:
        if column not in old_aligned or column not in new_aligned:
            continue
        was = mask_values(mask_by_id, column, len(ids))
        changed = ~same_series(old_aligned[column], new_aligned[column])
        positions = np.flatnonzero(changed)
        if not len(positions):
            continue
        chunk = pd.DataFrame({
            "match_id": np.asarray(ids, dtype=object)[positions],
            "column": column,
            "old_value": old_aligned[column].to_numpy()[positions],
            "new_value": new_aligned[column].to_numpy()[positions],
            "was_imputed": was[positions],
            "changed": True,
            "imputation_method": method.upper(),
            "dataset_type": dataset_type,
            "pipeline_stage": stage,
            "reason": np.where(was[positions], reason_masked, reason_observed),
        })
        records.append(chunk)


raw = read(BASE_FEATURES)
masked_source = read(MASKED_SOURCE)
source_mask = read(SOURCE_MASK)
if raw["match_id"].duplicated().any() or masked_source["match_id"].duplicated().any():
    raise ValueError("Duplicate source match_id")
if raw["match_id"].tolist() != masked_source["match_id"].tolist():
    raise ValueError("Raw and artificial-missingness source row IDs differ")

# Recreate step5_1's dataframe sorting and positional mask transformation.
positions = masked_source.reset_index().sort_values("kickoff_utc").index.to_numpy()
sorted_source = masked_source.sort_values("kickoff_utc").reset_index(drop=True)
sorted_mask = source_mask.iloc[positions].reset_index(drop=True)
if sorted_source["match_id"].tolist() != masked_source.iloc[positions]["match_id"].tolist():
    raise ValueError("Could not recreate split mask row ordering")

raw_by_id = raw.set_index("match_id")
integrity = {"train": [], "test": []}
summary_rows = []
change_records = []
candidates = {}
alignment_ok = {"train": True, "test": True}
split_idx = int(len(sorted_source) * 0.8)

for dataset_type, lo, hi in [("train", 0, split_idx), ("test", split_idx, len(sorted_source))]:
    expected_split = sorted_source.iloc[lo:hi].reset_index(drop=True)
    expected_mask = sorted_mask.iloc[lo:hi].reset_index(drop=True)
    split = read(SPLIT_DIR / f"bet365_{dataset_type}.parquet")
    mask = read(SPLIT_DIR / f"bet365_{dataset_type}_mask.parquet")
    mask_align = (
        split["match_id"].tolist() == expected_split["match_id"].tolist()
        and mask.reset_index(drop=True).equals(expected_mask)
        and len(split) == len(mask)
        and list(mask.columns) == list(source_mask.columns)
    )
    tracked_mask_semantics = True
    raw_split = raw_by_id.reindex(split["match_id"]).reset_index()
    for column in mask.columns:
        was = mask_values(mask, column, len(mask))
        tracked_mask_semantics &= bool(split[column].reset_index(drop=True)[was].isna().all())
        tracked_mask_semantics &= bool(same_series(raw_split[column][~was], split[column][~was]).all())
    mask_align &= tracked_mask_semantics
    alignment_ok[dataset_type] = mask_align

    for method in METHODS:
        ids = split["match_id"].tolist()
        original = raw_by_id.reindex(ids).reset_index()
        imputed = read(IMPUTATION_DIR / f"{method}_{dataset_type}.parquet")
        candidate = read(CANDIDATE_DIR / f"{method}_{dataset_type}_candidate.parquet")
        candidates[(method, dataset_type)] = candidate
        stages = [(imputed, candidate, "imputation_to_candidate_train",
                   "masked domain correction", "restored raw observed feature")]
        if dataset_type == "test":
            consistency = read(CONSISTENCY_DIR / f"{method}_test_corrected.parquet")
            stages = [
                (imputed, consistency, "imputation_to_consistency_test",
                 "masked consistency reconstruction", "restored raw observed feature"),
                (consistency, candidate, "consistency_to_candidate_test",
                 "masked constraint correction", "restored raw observed feature"),
            ]
        for old, new, stage, reason_masked, reason_observed in stages:
            record_changes(change_records, dataset_type, method, stage, old, new, mask, ids, reason_masked, reason_observed)

        candidate_aligned = align_by_id(candidate, ids, "candidate")
        feature_cols = list(mask.columns)
        row_ok = len(candidate) == len(split)
        unique_ok = candidate["match_id"].is_unique
        order_ok = candidate["match_id"].tolist() == ids
        columns_ok = list(candidate.columns) == list(split.columns) == list(imputed.columns)
        unmasked_changes = 0
        if dataset_type == "train":
            correction_summary = read(CANDIDATE_DIR / "training_correction_summary_candidate.csv")
            correction_row = correction_summary[correction_summary.method == method.upper()]
            if len(correction_row) != 1:
                raise ValueError(f"Missing train correction summary for {method}")
            masked_restore_changes = int(correction_row.iloc[0]["masked_values_changed_during_restore"])
        else:
            consistency_summary = read(CONSISTENCY_DIR / "consistency_correction_summary.csv")
            constraint_summary = read(CANDIDATE_DIR / "constraint_correction_summary_candidate.csv")
            consistency_row = consistency_summary[consistency_summary.method == method.upper()]
            constraint_row = constraint_summary[constraint_summary.method == method.upper()]
            if len(consistency_row) != 1 or len(constraint_row) != 1:
                raise ValueError(f"Missing test correction summaries for {method}")
            masked_restore_changes = int(consistency_row.iloc[0]["masked_values_changed_during_restore"]) + int(constraint_row.iloc[0]["masked_values_changed_during_restore"])
        masked_preserved = masked_restore_changes == 0
        missing_masked = 0
        nonfinite = 0
        for column in feature_cols:
            was = mask_values(mask, column, len(ids))
            original_values = original[column].reset_index(drop=True)
            final_values = candidate_aligned[column].reset_index(drop=True)
            equal_original = same_series(original_values, final_values)
            unmasked_changes += int((~was & ~equal_original).sum())
            missing_masked += int(final_values.iloc[np.flatnonzero(was)].isna().sum())
            numeric = pd.to_numeric(final_values, errors="coerce")
            nonfinite += int(np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).sum())
        status_checks = {
            "row_count_same": row_ok,
            "match_id_unique": unique_ok,
            "match_id_order_preserved": order_ok,
            "feature_columns_same": columns_ok,
            "mask_alignment_verified": mask_align,
            "unmasked_cells_unchanged_exact": unmasked_changes == 0,
            "masked_correction_values_preserved": masked_preserved,
            "masked_values_nonmissing": missing_masked == 0,
            "no_infinite_feature_values": nonfinite == 0,
        }
        all_pass = all(status_checks.values())
        integrity_row = {
            "imputation_method": method.upper(),
            "dataset_type": dataset_type,
            "rows": len(candidate),
            "expected_rows": len(split),
            "total_feature_cells": len(ids) * len(feature_cols),
            "masked_cells": int(sum(mask_values(mask, c, len(mask)).sum() for c in feature_cols)),
            "changed_unmasked_cells": unmasked_changes,
            "masked_values_changed_during_restore": masked_restore_changes,
            "masked_values_missing": missing_masked,
            "infinite_feature_values": nonfinite,
            **status_checks,
            "status": "VERIFIED" if all_pass else "FAILED",
        }
        integrity[dataset_type].append(integrity_row)
        summary_rows.append(integrity_row.copy())

# Write audit artifacts before any verified files are published.
change_columns = ["match_id", "column", "old_value", "new_value", "was_imputed", "changed", "imputation_method", "dataset_type", "pipeline_stage", "reason"]
changes_df = pd.concat(change_records, ignore_index=True) if change_records else pd.DataFrame(columns=change_columns)
pd.DataFrame(integrity["train"]).to_csv(REPORT_DIR / "phase3_train_integrity.csv", index=False)
pd.DataFrame(integrity["test"]).to_csv(REPORT_DIR / "phase3_test_integrity.csv", index=False)
changes_df.to_csv(REPORT_DIR / "phase3_correction_changes.csv", index=False)
pd.DataFrame(summary_rows).to_csv(REPORT_DIR / "phase3_summary.csv", index=False)

if not all(row["status"] == "VERIFIED" for row in summary_rows):
    raise SystemExit("At least one data/method integrity gate failed; no verified parquet files were published.")

# Publish only after all six candidates pass every exact integrity gate.
if VERIFIED_DIR.exists() and any(VERIFIED_DIR.iterdir()):
    raise FileExistsError(f"Refusing to overwrite verified data: {VERIFIED_DIR}")
VERIFIED_DIR.mkdir(parents=True, exist_ok=True)
for (method, dataset_type), candidate in candidates.items():
    out = VERIFIED_DIR / f"{method}_{dataset_type}_verified.parquet"
    candidate.to_parquet(out, index=False)

# Read back persisted files and recheck the central acceptance criterion.
for method in METHODS:
    for dataset_type in SPLITS:
        split = read(SPLIT_DIR / f"bet365_{dataset_type}.parquet")
        mask = read(SPLIT_DIR / f"bet365_{dataset_type}_mask.parquet")
        original = raw_by_id.reindex(split["match_id"]).reset_index()
        persisted = read(VERIFIED_DIR / f"{method}_{dataset_type}_verified.parquet")
        if persisted["match_id"].tolist() != split["match_id"].tolist():
            raise ValueError(f"Persisted ID order failure: {method}/{dataset_type}")
        changed = 0
        for column in mask.columns:
            was = mask_values(mask, column, len(mask))
            changed += int((~was & ~same_series(original[column], persisted[column])).sum())
        if changed != 0:
            raise ValueError(f"Persisted unmasked changes: {method}/{dataset_type}: {changed}")

print(f"All six candidates passed exact integrity gates. Verified data: {VERIFIED_DIR}")
print(f"Audit reports: {REPORT_DIR}")
