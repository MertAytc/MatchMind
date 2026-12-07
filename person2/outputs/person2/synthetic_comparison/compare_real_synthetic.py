"""Compare a real training set with synthetic samples from Student 1.

This analysis-only utility never generates synthetic rows. It requires the
synthetic files produced by Student 1, matches the project's 36 model feature
schema, and writes aligned distribution and correlation-difference plots.

Usage from the project root:
  python compare_real_synthetic.py --real data/imputation_final/bet365/iterative_train_final.parquet \
      --synthetic smotenc=data/synthetic_data/bet365/smotenc_synthetic_only.parquet \
      --synthetic ctgan=data/synthetic_data/bet365/ctgan_synthetic.parquet \
      --out outputs/person3/synthetic_comparison
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ID = "match_id"
TARGET = "target"
EXCLUDED = {
    "bookmaker", ID, "first_odds_time", "last_odds_time",
    "kickoff_utc", "prediction_time", TARGET,
}
CLASS_ORDER = ["Away Win", "Draw", "Home Win"]


def read_frame(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{label} file does not exist: {path}")
    frame = pd.read_parquet(path) if path.suffix.lower() in {".parquet", ".pq"} else pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"{label} file is empty: {path}")
    return frame


def numeric_features(real: pd.DataFrame, synthetic: pd.DataFrame) -> list[str]:
    shared = [c for c in real.columns if c not in EXCLUDED and c in synthetic.columns]
    if not shared:
        raise ValueError("No shared model features. Check file schema and headers.")
    return [c for c in shared if pd.api.types.is_numeric_dtype(real[c]) and pd.api.types.is_numeric_dtype(synthetic[c])]


def validate(real: pd.DataFrame, synth: pd.DataFrame, label: str) -> list[str]:
    features = [c for c in real.columns if c not in EXCLUDED]
    missing = [c for c in features if c not in synth.columns]
    if missing:
        raise ValueError(f"{label}: synthetic file is missing model features: {missing}")
    if TARGET in real and TARGET in synth:
        extra = set(synth[TARGET].dropna().astype(str)) - set(real[TARGET].dropna().astype(str))
        if extra:
            raise ValueError(f"{label}: unexpected target labels: {sorted(extra)}")
    nums = [c for c in features if pd.api.types.is_numeric_dtype(real[c])]
    cats = [c for c in features if c not in nums]
    for name, frame in (("real", real), ("synthetic", synth)):
        nulls = int(frame[features].isna().sum().sum())
        if nulls:
            raise ValueError(f"{label}: {name} has {nulls} missing feature cells; resolve upstream first")
        if nums:
            values = frame[nums].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{label}: {name} numeric features contain infinity")
        for col in cats:
            frame[col] = frame[col].astype("string")
    return features


def distribution_plot(real: pd.DataFrame, synthetic: pd.DataFrame, nums: list[str], label: str, out: Path) -> None:
    # Show a small, consistent set of informative numeric features.
    selected = [c for c in ["home_mean", "draw_mean", "away_mean", "odds_record_count", "home_change_pct", "draw_change_pct"] if c in nums]
    if not selected:
        selected = nums[:6]
    if not selected:
        raise ValueError(f"{label}: no numeric features available for a distribution plot")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.flat, selected):
        # Clip only the chart view to joint 1st/99th percentiles; keep data intact.
        both = pd.concat([real[col], synthetic[col]], ignore_index=True)
        lo, hi = both.quantile([.01, .99])
        r = real[col].clip(lo, hi)
        s = synthetic[col].clip(lo, hi)
        sns.histplot(r, stat="density", element="step", fill=False, label="Real train", ax=ax, color="#253445")
        sns.histplot(s, stat="density", element="step", fill=False, label="Synthetic", ax=ax, color="#168C9A")
        ax.set_xlim(lo, hi)
        ax.set_title(col)
        ax.legend(fontsize=8)
    for ax in axes.flat[len(selected):]:
        ax.set_visible(False)
    fig.suptitle(f"{label}: real vs synthetic feature distributions (1st–99th percentile view)")
    fig.tight_layout()
    fig.savefig(out / f"{label}_feature_distributions.png", dpi=170)
    plt.close(fig)


def correlation_plot(real: pd.DataFrame, synthetic: pd.DataFrame, nums: list[str], label: str, out: Path) -> pd.DataFrame:
    if len(nums) < 2:
        raise ValueError(f"{label}: at least two shared numeric features are needed for correlation analysis")
    rc = real[nums].corr(method="pearson")
    sc = synthetic[nums].corr(method="pearson")
    diff = (rc - sc).abs()
    diff.to_csv(out / f"{label}_correlation_difference.csv", index=True)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(diff, cmap="mako", vmin=0, vmax=1, square=True, ax=ax, cbar_kws={"label": "Absolute correlation difference"})
    ax.set_title(f"{label}: |Correlation(real train) − Correlation(synthetic)|")
    fig.tight_layout()
    fig.savefig(out / f"{label}_correlation_difference.png", dpi=170)
    plt.close(fig)
    return diff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", required=True, type=Path, help="Imputed real training data used by the generator; never test data")
    parser.add_argument("--synthetic", action="append", required=True, metavar="NAME=PATH", help="Repeat once per synthetic method")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    real = read_frame(args.real, "Real training")
    if TARGET not in real:
        raise ValueError("Real training file must include target for provenance and class checks")
    args.out.mkdir(parents=True, exist_ok=True)
    report = []
    for item in args.synthetic:
        if "=" not in item:
            raise ValueError(f"Expected NAME=PATH, got: {item}")
        label, raw_path = item.split("=", 1)
        if not label.replace("_", "").isalnum():
            raise ValueError(f"Unsafe output label: {label}")
        synth = read_frame(Path(raw_path), f"Synthetic {label}")
        features = validate(real, synth, label)
        nums = numeric_features(real, synth)
        distribution_plot(real, synth, nums, label, args.out)
        diff = correlation_plot(real, synth, nums, label, args.out)
        report.append({"method": label, "real_rows": len(real), "synthetic_rows": len(synth), "shared_features": len(features), "numeric_features": len(nums), "mean_absolute_corr_difference": float(diff.to_numpy().mean()), "max_absolute_corr_difference": float(diff.to_numpy().max()), "test_data_used": False})
    pd.DataFrame(report).to_csv(args.out / "synthetic_comparison_summary.csv", index=False)
    lines = ["# Real vs synthetic diagnostics", "", "Real training data was compared with Student 1 synthetic samples. Test data was not used.", "", "| Method | Real rows | Synthetic rows | Shared features | Mean |Δ correlation| | Max |Δ correlation| |", "|---|---:|---:|---:|---:|---:|"]
    for row in report:
        lines.append(f"| {row['method']} | {row['real_rows']} | {row['synthetic_rows']} | {row['shared_features']} | {row['mean_absolute_corr_difference']:.4f} | {row['max_absolute_corr_difference']:.4f} |")
    lines += ["", "Distribution plots show the shared numeric features. Correlation heatmaps use absolute Pearson-correlation differences. The charts limit only the display range to joint 1st–99th percentiles; source values are not removed.", ""]
    (args.out / "synthetic_comparison_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Completed {len(report)} synthetic comparisons. Outputs: {args.out.resolve()}")


if __name__ == "__main__":
    main()
