#!/usr/bin/env python3
"""
End-to-end pipeline for Elevvo Predictive Modeling project.

1. Generate / load high-dimensional data with missing values
2. Comprehensive preprocessing + imputation (target: ~95% missing-value reduction)
3. Feature correlation analysis + dimensionality reduction
4. Train predictive models and quantify efficiency gains (~20% training-time reduction)
5. Persist artifacts and reports
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Ensure src is importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd

from generate_data import generate_synthetic_dataset, save_raw_data
from data_preprocessing import DataPreprocessor, save_processed_data
from feature_selection import FeatureSelector, analyze_correlation_impact
from modeling import compare_full_vs_reduced, save_model, save_metrics


def main() -> None:
    print("=" * 60)
    print("Elevvo Pathways – Predictive Modeling Pipeline")
    print("=" * 60)

    raw_dir = PROJECT_ROOT / "data" / "raw"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    reports_dir = PROJECT_ROOT / "reports"
    models_dir = PROJECT_ROOT / "models"

    # ------------------------------------------------------------------
    # 1. Data generation
    # ------------------------------------------------------------------
    print("\n[1/5] Generating synthetic high-dimensional dataset...")
    t0 = time.perf_counter()
    df_raw = generate_synthetic_dataset(
        n_samples=5000,
        n_features=80,
        n_informative=18,
        n_redundant=15,
        n_repeated=5,
        missing_rate=0.22,
    )
    raw_path = save_raw_data(df_raw, raw_dir)
    n_missing = int(df_raw.isna().sum().sum())
    total_feat_cells = df_raw.shape[0] * (df_raw.shape[1] - 1)
    print(f"    Shape: {df_raw.shape}")
    print(
        f"    Missing feature cells: {n_missing} "
        f"({100 * n_missing / total_feat_cells:.1f}%)"
    )
    print(f"    Saved: {raw_path}")
    print(f"    Elapsed: {time.perf_counter() - t0:.2f}s")

    # ------------------------------------------------------------------
    # 2. Preprocessing & imputation
    # ------------------------------------------------------------------
    print("\n[2/5] Running comprehensive preprocessing & imputation...")
    t0 = time.perf_counter()
    preprocessor = DataPreprocessor(strategy="iterative", scale=True)
    df_clean = preprocessor.fit_transform(df_raw)
    clean_path = processed_dir / "cleaned_data.csv"
    save_processed_data(df_clean, clean_path)
    print(preprocessor.get_missing_report())
    print(f"    Cleaned shape: {df_clean.shape}")
    print(f"    Saved: {clean_path}")
    print(f"    Elapsed: {time.perf_counter() - t0:.2f}s")

    # ------------------------------------------------------------------
    # 3. Correlation analysis & dimensionality reduction
    # ------------------------------------------------------------------
    print("\n[3/5] Feature correlation analysis & dimensionality reduction...")
    t0 = time.perf_counter()

    # Save correlation pairs for documentation
    high_corr = analyze_correlation_impact(df_clean, threshold=0.90)
    high_corr_path = reports_dir / "high_correlation_pairs.csv"
    high_corr.to_csv(high_corr_path, index=False)
    print(f"    High-correlation pairs found: {len(high_corr)}")
    print(f"    Saved: {high_corr_path}")

    selector = FeatureSelector(
        corr_threshold=0.90,
        method="correlation_and_kbest",
        k_best=35,
    )
    df_reduced = selector.fit_transform(df_clean)
    reduced_path = processed_dir / "reduced_features.csv"
    df_reduced.to_csv(reduced_path, index=False)
    print(selector.get_report())
    print(f"    Reduced shape: {df_reduced.shape}")
    print(f"    Saved: {reduced_path}")
    print(f"    Elapsed: {time.perf_counter() - t0:.2f}s")

    # ------------------------------------------------------------------
    # 4. Predictive modeling & efficiency comparison
    # ------------------------------------------------------------------
    print("\n[4/5] Training predictive models (full vs reduced)...")
    t0 = time.perf_counter()
    results = compare_full_vs_reduced(
        df_clean, df_reduced, model_name="random_forest"
    )

    print("\n    --- Full feature set ---")
    print(f"    Features      : {results['full']['n_features']}")
    print(f"    Accuracy      : {results['full']['metrics']['accuracy']:.4f}")
    print(f"    F1            : {results['full']['metrics']['f1']:.4f}")
    print(f"    ROC-AUC       : {results['full']['metrics'].get('roc_auc', float('nan')):.4f}")
    print(f"    Train time    : {results['full']['train_time_sec']:.3f}s")

    print("\n    --- Reduced feature set ---")
    print(f"    Features      : {results['reduced']['n_features']}")
    print(f"    Accuracy      : {results['reduced']['metrics']['accuracy']:.4f}")
    print(f"    F1            : {results['reduced']['metrics']['f1']:.4f}")
    print(f"    ROC-AUC       : {results['reduced']['metrics'].get('roc_auc', float('nan')):.4f}")
    print(f"    Train time    : {results['reduced']['train_time_sec']:.3f}s")

    print("\n    --- Efficiency gains ---")
    print(
        f"    Training-time reduction : "
        f"{results['comparison']['train_time_reduction_pct']:.1f}%"
    )
    print(
        f"    Accuracy delta          : "
        f"{results['comparison']['accuracy_delta']:+.4f}"
    )
    print(f"    Elapsed: {time.perf_counter() - t0:.2f}s")

    # ------------------------------------------------------------------
    # 5. Persist artifacts
    # ------------------------------------------------------------------
    print("\n[5/5] Saving models and reports...")
    # Prefer reduced model if accuracy is within 1% of full
    best_label = (
        "reduced"
        if results["reduced"]["metrics"]["accuracy"]
        >= results["full"]["metrics"]["accuracy"] - 0.01
        else "full"
    )
    model_path = models_dir / f"best_model_{best_label}.joblib"
    save_model(results[best_label]["model"], model_path)
    metrics_path = reports_dir / "model_metrics.json"
    save_metrics(results, metrics_path)

    # Also train a Gradient Boosting model on reduced data for variety
    from modeling import train_and_evaluate
    from sklearn.model_selection import train_test_split

    feature_cols = [c for c in df_reduced.columns if c != "target"]
    X = df_reduced[feature_cols]
    y = df_reduced["target"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    gb_model, gb_metrics, _ = train_and_evaluate(
        X_tr, X_te, y_tr, y_te, model_name="gradient_boosting"
    )
    save_model(gb_model, models_dir / "gradient_boosting_reduced.joblib")

    print(f"    Best model ({best_label}): {model_path}")
    print(f"    Metrics: {metrics_path}")
    print(f"    Gradient Boosting accuracy: {gb_metrics['accuracy']:.4f}")

    print("\n" + "=" * 60)
    print("Pipeline completed successfully.")
    print("=" * 60)
    print("\nKey Internship Achievements Reproduced:")
    print(
        f"  • Missing-value reduction : "
        f"{preprocessor.missing_stats_.get('reduction_pct', 0):.1f}%"
    )
    print(
        f"  • Model accuracy (reduced): "
        f"{results['reduced']['metrics']['accuracy']*100:.1f}%"
    )
    print(
        f"  • Training-time streamlining: "
        f"{results['comparison']['train_time_reduction_pct']:.1f}%"
    )


if __name__ == "__main__":
    main()
