"""Build class-wise ROC/PR curves from verified common final-test scores.

The script validates row counts, match-id order where available, target order,
class probability columns, and probability ranges before drawing anything.
It intentionally omits Perceptron because the supplied final prediction file
contains hard labels only, not continuous decision scores.
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


CLASSES = ["Away Win", "Draw", "Home Win"]
TABNET_LABELS = {0: "Away Win", 1: "Draw", 2: "Home Win"}
COLORS = {
    "CatBoost": "#2878B5",
    "XGBoost": "#E1812C",
    "LightGBM": "#2A9D59",
    "TabNet": "#B44B88",
}
EXPECTED_ROWS = 12_592
DEFAULT_TABNET_MEMBER = (
    "MatchMind_Person3_Final_Delivery/final_test/tabnet_test_predictions.csv"
)


def _read_tabnet_predictions(archive: Path, member: str) -> pd.DataFrame:
    with zipfile.ZipFile(archive) as zf:
        if member not in zf.namelist():
            raise ValueError(f"TabNet predictions not found in ZIP: {member}")
        return pd.read_csv(io.BytesIO(zf.read(member)))


def _validate_probabilities(name: str, frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    scores = frame[columns].to_numpy(dtype=float)
    if scores.ndim != 2 or scores.shape[1] != len(CLASSES):
        raise ValueError(f"{name}: expected three class-score columns.")
    if not np.isfinite(scores).all():
        raise ValueError(f"{name}: class scores contain NaN or infinite values.")
    if ((scores < -1e-6) | (scores > 1 + 1e-6)).any():
        raise ValueError(f"{name}: scores are outside [0, 1].")
    if not np.allclose(scores.sum(axis=1), 1.0, atol=2e-3):
        raise ValueError(f"{name}: rows do not sum to one; expected class probabilities.")
    return scores


def _metric_rows(name: str, y: np.ndarray, scores: np.ndarray) -> list[dict[str, object]]:
    rows = []
    binary = np.column_stack([y == label for label in CLASSES])
    aucs, aps = [], []
    for idx, label in enumerate(CLASSES):
        auc_value = float(roc_auc_score(binary[:, idx], scores[:, idx]))
        ap_value = float(average_precision_score(binary[:, idx], scores[:, idx]))
        aucs.append(auc_value)
        aps.append(ap_value)
        rows.append({
            "model": name,
            "class": label,
            "roc_auc_ovr": auc_value,
            "average_precision": ap_value,
            "positive_count": int(binary[:, idx].sum()),
            "test_prevalence": float(binary[:, idx].mean()),
        })
    rows.append({
        "model": name,
        "class": "Macro average",
        "roc_auc_ovr": float(np.mean(aucs)),
        "average_precision": float(np.mean(aps)),
        "positive_count": len(y),
        "test_prevalence": np.nan,
    })
    return rows


def build(args: argparse.Namespace) -> None:
    cat = pd.read_csv(args.catboost_predictions)
    tree = pd.read_csv(args.xgb_lightgbm_predictions)
    tab = _read_tabnet_predictions(args.tabnet_zip, args.tabnet_member)

    required_cat = {"match_id", "actual", "prob_Away Win", "prob_Draw", "prob_Home Win"}
    required_tree = {
        "match_id", "actual",
        "prob_xgboost_Away Win", "prob_xgboost_Draw", "prob_xgboost_Home Win",
        "prob_lightgbm_Away Win", "prob_lightgbm_Draw", "prob_lightgbm_Home Win",
    }
    required_tab = {"y_true", "prob_away", "prob_draw", "prob_home"}
    for name, frame, required in [
        ("CatBoost", cat, required_cat),
        ("XGBoost/LightGBM", tree, required_tree),
        ("TabNet", tab, required_tab),
    ]:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name}: missing required columns: {sorted(missing)}")
        if len(frame) != EXPECTED_ROWS:
            raise ValueError(f"{name}: expected {EXPECTED_ROWS:,} rows; found {len(frame):,}.")

    ids = cat["match_id"].astype(str).to_numpy()
    y = cat["actual"].astype(str).to_numpy()
    if pd.Series(ids).duplicated().any():
        raise ValueError("CatBoost file has duplicate match_id values.")
    if not np.array_equal(tree["match_id"].astype(str).to_numpy(), ids):
        raise ValueError("XGBoost/LightGBM match_id order differs from CatBoost.")
    if not np.array_equal(tree["actual"].astype(str).to_numpy(), y):
        raise ValueError("XGBoost/LightGBM target order differs from CatBoost.")
    if not set(np.unique(y)).issubset(CLASSES) or set(np.unique(y)) != set(CLASSES):
        raise ValueError(f"Unexpected target labels: {sorted(set(np.unique(y)))}")

    tab_y = tab["y_true"].astype(int).map(TABNET_LABELS)
    if tab_y.isna().any() or not np.array_equal(tab_y.to_numpy(), y):
        raise ValueError("TabNet target sequence does not match the shared test target order.")

    score_columns = {
        "CatBoost": (cat, ["prob_Away Win", "prob_Draw", "prob_Home Win"]),
        "XGBoost": (tree, ["prob_xgboost_Away Win", "prob_xgboost_Draw", "prob_xgboost_Home Win"]),
        "LightGBM": (tree, ["prob_lightgbm_Away Win", "prob_lightgbm_Draw", "prob_lightgbm_Home Win"]),
        "TabNet": (tab, ["prob_away", "prob_draw", "prob_home"]),
    }
    scores = {
        name: _validate_probabilities(name, frame, columns)
        for name, (frame, columns) in score_columns.items()
    }

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    metric_rows = [row for name, matrix in scores.items() for row in _metric_rows(name, y, matrix)]
    pd.DataFrame(metric_rows).to_csv(args.metrics_csv, index=False, float_format="%.8f")

    prevalence = {label: float(np.mean(y == label)) for label in CLASSES}
    counts = {label: int(np.sum(y == label)) for label in CLASSES}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    fig.patch.set_facecolor("#F7FAFC")

    for col, label in enumerate(CLASSES):
        idx = CLASSES.index(label)
        is_positive = y == label
        roc_ax, pr_ax = axes[0, col], axes[1, col]
        roc_ax.plot([0, 1], [0, 1], color="#788596", linestyle="--", linewidth=1.4)
        pr_ax.axhline(prevalence[label], color="#788596", linestyle=":", linewidth=1.5)

        auc_values = {}
        ap_values = {}
        for name, matrix in scores.items():
            fpr, tpr, _ = roc_curve(is_positive, matrix[:, idx])
            roc_value = float(roc_auc_score(is_positive, matrix[:, idx]))
            precision, recall, _ = precision_recall_curve(is_positive, matrix[:, idx])
            ap_value = float(average_precision_score(is_positive, matrix[:, idx]))
            roc_ax.plot(fpr, tpr, color=COLORS[name], linewidth=2.0)
            pr_ax.plot(recall[::-1], precision[::-1], color=COLORS[name], linewidth=2.0)
            auc_values[name] = roc_value
            ap_values[name] = ap_value

        roc_ax.set_title(f"{label}  |  n={counts[label]:,} ({prevalence[label]:.1%})", fontsize=11, weight="bold")
        pr_ax.set_title(f"{label}  |  n={counts[label]:,} ({prevalence[label]:.1%})", fontsize=11, weight="bold")
        roc_ax.set_xlabel("False Positive Rate")
        pr_ax.set_xlabel("Recall")
        if col == 0:
            roc_ax.set_ylabel("True Positive Rate")
            pr_ax.set_ylabel("Precision")
        roc_ax.set_xlim(0, 1)
        roc_ax.set_ylim(0, 1.02)
        pr_ax.set_xlim(0, 1)
        pr_ax.set_ylim(0, 1.02)
        roc_ax.grid(alpha=0.18)
        pr_ax.grid(alpha=0.18)

        for ax, values, label_prefix, x, y_pos, va, ha in [
            (roc_ax, auc_values, "AUC", 0.98, 0.32, "top", "right"),
            (pr_ax, ap_values, "AP", 0.98, 0.98, "top", "right"),
        ]:
            ax.text(x, y_pos, label_prefix, transform=ax.transAxes, ha=ha, va=va,
                    fontsize=8, weight="bold", color="#24364B")
            for offset, name in enumerate(scores):
                spacing = 0.065 if ax is roc_ax else 0.075
                yy = y_pos - (offset + 1) * spacing
                ax.text(x, yy, f"{name}: {values[name]:.3f}", transform=ax.transAxes,
                        ha=ha, va="top", fontsize=7.7, color=COLORS[name],
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.2})

    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=COLORS[name], linewidth=2.4, label=name) for name in scores]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.925),
               ncol=4, frameon=False, fontsize=10)
    fig.suptitle("Combined ROC and Precision–Recall Curves", fontsize=19,
                 color="#102A4C", weight="bold", y=0.985)
    fig.text(0.5, 0.952,
             "Same final-test holdout · 12,592 matches · one-vs-rest evaluation",
             ha="center", va="center", color="#42566F", fontsize=10.5)
    fig.text(0.5, 0.018,
             "ROC dashed line: chance (AUC = 0.50) · PR dotted line: holdout class prevalence\n"
             "Perceptron omitted (no saved continuous scores). TabNet target order matches; its file has no match_id.",
             ha="center", va="bottom", color="#475569", fontsize=8.0, wrap=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.12, hspace=0.32, wspace=0.22)
    fig.savefig(args.out_png, dpi=240, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"Rows: {len(y):,}; unique CatBoost match IDs: {len(np.unique(ids)):,}")
    print("Model probability columns: finite, within [0,1], and sum to 1 within tolerance.")
    print("XGBoost/LightGBM IDs and targets match CatBoost row-for-row.")
    print("TabNet target sequence matches the shared holdout; TabNet file lacks match_id.")
    print(f"Saved chart: {args.out_png}")
    print(f"Saved per-class AUC/AP table: {args.metrics_csv}")
    print(pd.DataFrame(metric_rows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catboost-predictions", type=Path, required=True)
    parser.add_argument("--xgb-lightgbm-predictions", type=Path, required=True)
    parser.add_argument("--tabnet-zip", type=Path, required=True)
    parser.add_argument("--tabnet-member", default=DEFAULT_TABNET_MEMBER)
    parser.add_argument("--out-png", type=Path, required=True)
    parser.add_argument("--metrics-csv", type=Path, required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
