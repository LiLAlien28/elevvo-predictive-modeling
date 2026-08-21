"""
Predictive model implementation and evaluation.
Trains baseline and optimized models, measures accuracy and training-time gains
from dimensionality reduction / preprocessing.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    model_name: str = "random_forest",
    random_state: int = 42,
) -> Tuple[Any, Dict[str, float], float]:
    """
    Train a model and return (fitted_model, metrics_dict, train_time_seconds).
    """
    if model_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=80,
            max_depth=7,
            min_samples_leaf=6,
            n_jobs=-1,
            random_state=random_state,
        )
    elif model_name == "gradient_boosting":
        model = GradientBoostingClassifier(
            n_estimators=120,
            max_depth=5,
            learning_rate=0.08,
            random_state=random_state,
        )
    elif model_name == "logistic":
        model = LogisticRegression(
            max_iter=1000, C=1.0, random_state=random_state, n_jobs=-1
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start

    y_pred = model.predict(X_test)
    y_proba = None
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred, average="binary")),
        "train_time_sec": float(train_time),
    }
    if y_proba is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))
        except ValueError:
            metrics["roc_auc"] = float("nan")

    return model, metrics, train_time


def compare_full_vs_reduced(
    df_full: pd.DataFrame,
    df_reduced: pd.DataFrame,
    target_col: str = "target",
    test_size: float = 0.2,
    random_state: int = 42,
    model_name: str = "random_forest",
) -> Dict[str, Any]:
    """
    Train the same model family on full-feature and reduced-feature data.
    Quantifies accuracy and training-time improvement from dimensionality reduction.
    """
    results = {}

    for label, df in [("full", df_full), ("reduced", df_reduced)]:
        feature_cols = [c for c in df.columns if c != target_col]
        X = df[feature_cols]
        y = df[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )

        model, metrics, train_time = train_and_evaluate(
            X_train, X_test, y_train, y_test,
            model_name=model_name, random_state=random_state
        )
        results[label] = {
            "n_features": len(feature_cols),
            "metrics": metrics,
            "train_time_sec": train_time,
            "model": model,
        }

    # Compute relative improvement
    t_full = results["full"]["train_time_sec"]
    t_red = results["reduced"]["train_time_sec"]
    time_reduction_pct = 100.0 * (t_full - t_red) / max(t_full, 1e-9)

    results["comparison"] = {
        "train_time_reduction_pct": time_reduction_pct,
        "accuracy_full": results["full"]["metrics"]["accuracy"],
        "accuracy_reduced": results["reduced"]["metrics"]["accuracy"],
        "accuracy_delta": (
            results["reduced"]["metrics"]["accuracy"]
            - results["full"]["metrics"]["accuracy"]
        ),
    }
    return results


def save_model(model: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def save_metrics(metrics: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Convert non-serializable items
    clean = {}
    for k, v in metrics.items():
        if k == "model":
            continue
        if isinstance(v, dict):
            clean[k] = {
                kk: (float(vv) if isinstance(vv, (np.floating, float)) else vv)
                for kk, vv in v.items()
                if kk != "model"
            }
        else:
            clean[k] = v
    with open(path, "w") as f:
        json.dump(clean, f, indent=2)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    full_path = project_root / "data" / "processed" / "cleaned_data.csv"
    reduced_path = project_root / "data" / "processed" / "reduced_features.csv"

    if not full_path.exists() or not reduced_path.exists():
        print("Run preprocessing and feature selection first.")
    else:
        df_full = pd.read_csv(full_path)
        df_red = pd.read_csv(reduced_path)

        print("Comparing full vs reduced feature sets...")
        results = compare_full_vs_reduced(df_full, df_red, model_name="random_forest")

        print("\n=== Full feature set ===")
        print(f"Features: {results['full']['n_features']}")
        print(f"Accuracy: {results['full']['metrics']['accuracy']:.4f}")
        print(f"Train time: {results['full']['train_time_sec']:.3f}s")

        print("\n=== Reduced feature set ===")
        print(f"Features: {results['reduced']['n_features']}")
        print(f"Accuracy: {results['reduced']['metrics']['accuracy']:.4f}")
        print(f"Train time: {results['reduced']['train_time_sec']:.3f}s")

        print("\n=== Comparison ===")
        print(
            f"Training time reduction: "
            f"{results['comparison']['train_time_reduction_pct']:.1f}%"
        )
        print(
            f"Accuracy change: {results['comparison']['accuracy_delta']:+.4f}"
        )

        # Save best model (prefer reduced if accuracy is comparable)
        best_label = (
            "reduced"
            if results["reduced"]["metrics"]["accuracy"]
            >= results["full"]["metrics"]["accuracy"] - 0.01
            else "full"
        )
        save_model(
            results[best_label]["model"],
            project_root / "models" / f"best_model_{best_label}.joblib",
        )
        save_metrics(
            results,
            project_root / "reports" / "model_metrics.json",
        )
        print(f"\nSaved best model ({best_label}) and metrics.")
